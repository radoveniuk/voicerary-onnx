//! ONNX Runtime loading, execution providers and sessions with CPU fallback.
//!
//! A GPU session lives on a thread of its own and every call to it is waited
//! for with a deadline. A GPU driver fault (on NVIDIA laptops: nvlddmkm event
//! 153, a channel reset) can leave a DirectML call waiting forever on its
//! fence; without the deadline the whole conversion would hang. When a call
//! misses it, the GPU counts as lost for the rest of the process: the stuck
//! thread is abandoned with its session, every model continues on the CPU, and
//! the process ends without running the DLLs' exit code (`exit_now`).
//!
//! A driver reset (TDR) can also end a call in flight "successfully", with
//! stale buffers: another chunk's output. So after every GPU call the D3D12
//! device is asked whether it was removed, and a file during which the GPU
//! was lost is converted again on the CPU (`pipeline`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::OnceLock;
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use ort::ep;
use ort::session::Session;
use ort::session::builder::{GraphOptimizationLevel, SessionBuilder};
use ort::value::TensorRef;

static ENV: OnceLock<ort::environment::Environment> = OnceLock::new();

#[cfg(windows)]
const ORT_LIB: &str = "onnxruntime.dll";
#[cfg(target_os = "macos")]
const ORT_LIB: &str = "libonnxruntime.dylib";
#[cfg(all(unix, not(target_os = "macos")))]
const ORT_LIB: &str = "libonnxruntime.so";

/// Where the ONNX Runtime library is looked for, in order.
pub fn ort_candidates(explicit: Option<&Path>) -> Vec<PathBuf> {
    let mut v = vec![];
    if let Some(p) = explicit {
        v.push(if p.is_dir() { p.join(ORT_LIB) } else { p.to_path_buf() });
    }
    if let Some(p) = std::env::var_os("ORT_DYLIB_PATH") {
        v.push(PathBuf::from(p));
    }
    if let Some(dir) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
        v.push(dir.join(ORT_LIB));
        v.push(dir.join("runtime").join(ORT_LIB));
        // development layout: target/<profile>/rvc(.exe) next to ../../runtime
        if let Some(root) = dir.parent().and_then(Path::parent) {
            v.push(root.join("runtime").join(ORT_LIB));
        }
    }
    v
}

pub fn init(explicit: Option<&Path>) -> Result<PathBuf> {
    if ENV.get().is_some() {
        return Ok(PathBuf::new());
    }
    let candidates = ort_candidates(explicit);
    let path = candidates
        .iter()
        .find(|p| p.is_file())
        .cloned()
        .ok_or_else(|| anyhow!("ONNX Runtime library ({ORT_LIB}) not found; looked in: {}", display_list(&candidates)))?;
    let env = ort::init_from(&path)
        .map_err(|e| anyhow!("cannot load ONNX Runtime from {}: {e}", path.display()))?
        .with_name("rvc")
        .with_telemetry(false)
        .build()
        .map_err(|e| anyhow!("cannot initialise ONNX Runtime: {e}"))?;
    env.set_log_level(ort::logging::LogLevel::Error);
    let _ = ENV.set(env);
    Ok(path)
}

fn display_list(p: &[PathBuf]) -> String {
    p.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    Cpu,
    Dml,
    Cuda,
    Coreml,
    Openvino,
}

impl Backend {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "cpu" => Self::Cpu,
            "dml" | "directml" => Self::Dml,
            "cuda" => Self::Cuda,
            "coreml" => Self::Coreml,
            "openvino" => Self::Openvino,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Dml => "dml",
            Self::Cuda => "cuda",
            Self::Coreml => "coreml",
            Self::Openvino => "openvino",
        }
    }

    /// Whether the loaded ONNX Runtime was built with this provider.
    pub fn compiled_in(self) -> bool {
        use ort::ep::ExecutionProvider;
        match self {
            Self::Cpu => true,
            Self::Dml => ep::DirectML::is_available().unwrap_or(false),
            Self::Cuda => ep::CUDA::is_available().unwrap_or(false),
            Self::Coreml => ep::CoreML::is_available().unwrap_or(false),
            Self::Openvino => ep::OpenVINO::is_available().unwrap_or(false),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Device {
    pub backend: Backend,
    pub id: u32,
}

impl Device {
    pub const CPU: Device = Device { backend: Backend::Cpu, id: 0 };

    pub fn is_gpu(self) -> bool {
        self.backend != Backend::Cpu
    }
}

impl std::fmt::Display for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_gpu() { write!(f, "{}:{}", self.backend.name(), self.id) } else { write!(f, "cpu") }
    }
}

/// How to build one session.
#[derive(Clone, Debug)]
pub struct Spec {
    pub path: PathBuf,
    pub threads: usize,
    /// MLAS weight prepacking: faster GEMMs at the cost of a second weight copy.
    pub prepack: bool,
    /// Return the activation arena to the system after every run. For the big
    /// models that run once per chunk: their peak is not kept between runs.
    pub shrink: bool,
    /// Prepacked weights shared by identical sessions (the vocoder workers).
    pub shared: Option<ort::session::builder::PrepackedWeights>,
}

impl Spec {
    pub fn new(path: PathBuf, threads: usize) -> Self {
        Self { path, threads, prepack: true, shrink: false, shared: None }
    }
}

fn b(r: ort::session::builder::BuilderResult) -> Result<SessionBuilder> {
    r.map_err(|e| anyhow!("{e}"))
}

pub fn build(spec: &Spec, device: Device) -> Result<Session> {
    let env = ENV.get().ok_or_else(|| anyhow!("ONNX Runtime is not initialised"))?;
    let mut sb = Session::builder(env).map_err(|e| anyhow!("{e}"))?;
    sb = b(sb.with_optimization_level(GraphOptimizationLevel::All))?;
    sb = b(sb.with_log_level(ort::logging::LogLevel::Error))?;
    match device.backend {
        Backend::Cpu => {
            sb = b(sb.with_intra_threads(spec.threads.max(1)))?;
            sb = b(sb.with_inter_threads(1))?;
            sb = b(sb.with_prepacking(spec.prepack))?;
            if let Some(w) = &spec.shared {
                sb = b(sb.with_prepacked_weights(w))?;
            }
            // several sessions run side by side; spinning threads would steal
            // the cores the others need
            sb = b(sb.with_intra_op_spinning(std::env::var_os("RVC_SPIN").is_some()))?;
        }
        Backend::Dml => {
            // DirectML requires sequential execution without memory patterns.
            sb = b(sb.with_memory_pattern(false))?;
            sb = b(sb.with_parallel_execution(false))?;
            sb = b(sb.with_intra_threads(1))?;
            sb = b(sb.with_execution_providers([ep::DirectML::default().with_device_id(device.id as i32).build().error_on_failure()]))?;
        }
        Backend::Cuda => {
            sb = b(sb.with_intra_threads(1))?;
            sb = b(sb.with_execution_providers([ep::CUDA::default().with_device_id(device.id as i32).build().error_on_failure()]))?;
        }
        Backend::Coreml => {
            sb = b(sb.with_execution_providers([ep::CoreML::default().build().error_on_failure()]))?;
        }
        Backend::Openvino => {
            sb = b(sb.with_intra_threads(spec.threads.max(1)))?;
            sb = b(sb.with_execution_providers([ep::OpenVINO::default().with_device_type("CPU").build().error_on_failure()]))?;
        }
    }
    sb.commit_from_file(&spec.path)
        .map_err(|e| anyhow!("cannot load {} on {device}: {e}", spec.path.display()))
}

/// An input tensor owned by the caller, so a failed run can be repeated.
pub enum Input<'a> {
    F32(&'a str, Vec<i64>, &'a [f32]),
    I64(&'a str, Vec<i64>, &'a [i64]),
}

pub struct Output {
    pub shape: Vec<i64>,
    pub data: Vec<f32>,
}

// --- GPU watchdog -------------------------------------------------------------

/// Set once a GPU call missed its deadline or the GPU went away.
static GPU_LOST: AtomicBool = AtomicBool::new(false);
/// Threads of a CPU session standing in for a GPU one (0: the GPU spec's).
static CPU_THREADS: AtomicUsize = AtomicUsize::new(0);

pub fn gpu_lost() -> bool {
    GPU_LOST.load(Ordering::Relaxed)
}

pub fn set_cpu_threads(n: usize) {
    CPU_THREADS.store(n, Ordering::Relaxed);
}

fn lose_gpu(why: &str) {
    if !GPU_LOST.swap(true, Ordering::Relaxed) {
        crate::warn(&format!("{why}; the GPU is given up and the rest runs on the CPU"));
    }
}

/// How long one GPU call may take: 60 s (RVC_GPU_TIMEOUT), three times that
/// for a model's first call and each new input shape, which include
/// DirectML's graph compilation. Normal calls take well under a second.
fn gpu_deadline(new_shape: bool) -> Duration {
    let base = std::env::var("RVC_GPU_TIMEOUT").ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|v| *v > 0.0).unwrap_or(60.0);
    Duration::from_secs_f64(if new_shape { base * 3.0 } else { base })
}

/// What a GPU call that never came back left behind.
#[derive(Debug)]
pub struct GpuStalled {
    pub label: &'static str,
    pub device: Device,
    pub seconds: f64,
}

impl std::fmt::Display for GpuStalled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} on {} did not answer in {:.0}s", self.label, self.device, self.seconds)
    }
}

impl std::error::Error for GpuStalled {}

/// DXGI_ERROR_DEVICE_REMOVED / _HUNG / _RESET / ACCESS_LOST and friends: the
/// device is gone for every session, not just the failing one.
fn device_lost(e: &anyhow::Error) -> bool {
    let text = format!("{e:#}").to_ascii_lowercase();
    ["887a0005", "887a0006", "887a0007", "887a0020", "device_removed", "device removed", "device_hung", "device hung"].iter().any(|k| text.contains(k))
}

/// The D3D12 devices DirectML runs on, by adapter. D3D12 devices are
/// singletons per adapter and process, so these are the very devices ORT's
/// sessions use; holding them keeps a removed one around to ask.
#[cfg(windows)]
static D3D12: std::sync::Mutex<Vec<(u32, D3d12)>> = std::sync::Mutex::new(Vec::new());

#[cfg(windows)]
struct D3d12(windows::Win32::Graphics::Direct3D12::ID3D12Device);

// D3D12 devices are free-threaded.
#[cfg(windows)]
unsafe impl Send for D3d12 {}

/// Remember the D3D12 device of a GPU, once DirectML has created it.
#[cfg(windows)]
fn watch_device(device: Device) {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::D3D12CreateDevice;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
    if device.backend != Backend::Dml {
        return;
    }
    let mut g = D3D12.lock().unwrap_or_else(|p| p.into_inner());
    if g.iter().any(|(id, _)| *id == device.id) {
        return;
    }
    let found = unsafe {
        CreateDXGIFactory1::<IDXGIFactory1>().and_then(|f| f.EnumAdapters1(device.id)).ok().and_then(|adapter| {
            let mut d = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut d).ok().and(d)
        })
    };
    if let Some(d) = found {
        g.push((device.id, D3d12(d)));
    }
}

#[cfg(not(windows))]
fn watch_device(_: Device) {}

/// The HRESULT (hex) with which the driver reset this GPU, once it has
/// (TDR; nvlddmkm event 153 on NVIDIA laptops). DirectML calls in flight
/// during a reset can come back without an error, holding stale buffers
/// (another chunk's output), so each GPU result is checked against this.
#[cfg(windows)]
fn gpu_reset(device: Device) -> Option<String> {
    let g = D3D12.lock().unwrap_or_else(|p| p.into_inner());
    let (_, d) = g.iter().find(|(id, _)| *id == device.id && device.backend == Backend::Dml)?;
    unsafe { d.0.GetDeviceRemovedReason() }.err().map(|e| format!("{:08x}", e.code().0 as u32))
}

#[cfg(not(windows))]
fn gpu_reset(_: Device) -> Option<String> {
    None
}

/// A GPU of these that its driver reset counts as lost from now on.
pub fn check_gpus(devices: &[Device]) {
    for &d in devices.iter().filter(|d| d.is_gpu()) {
        if let Some(code) = gpu_reset(d) {
            lose_gpu(&format!("{d} was reset by its driver (0x{code})"));
        }
    }
}

/// Held for every GPU call: one model at a time on the GPU. Both driver
/// resets in the engine's log (laptop on battery) struck while the encoder
/// of one chunk and the vocoder of the one before ran on it together; on
/// mains power running them together never failed. It costs no speed.
static GPU_BUSY: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// When a test reset strikes: some ms into a call, or once it has returned
/// (a call that came back without an error, holding stale buffers).
#[derive(Clone, Copy, PartialEq)]
enum TestReset {
    During(u64),
    After,
}

/// RVC_TEST_GPU_RESET=<label>:<n>[:<ms>|:after]: <ms> (default 30) into the
/// n-th call of that model on a GPU, or right after it, its D3D12 device is
/// removed, as by a driver reset (only within this process). For testing the
/// reset checks.
fn test_reset(label: &str, call: usize) -> Option<TestReset> {
    let v = std::env::var("RVC_TEST_GPU_RESET").ok()?;
    v.split(',').find_map(|s| {
        let mut p = s.split(':');
        (p.next()? == label && p.next()?.trim().parse::<usize>().ok()? == call).then(|| match p.next().map(str::trim) {
            Some("after") => TestReset::After,
            m => TestReset::During(m.and_then(|m| m.parse().ok()).unwrap_or(30)),
        })
    })
}

#[cfg(windows)]
fn remove_device(device: Device) {
    use windows::core::Interface;
    let g = D3D12.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(d5) = g.iter().find(|(id, _)| *id == device.id).and_then(|(_, d)| d.0.cast::<windows::Win32::Graphics::Direct3D12::ID3D12Device5>().ok()) {
        unsafe { d5.RemoveDevice() };
        crate::trace::line(&format!("test: {device} removed"));
    }
}

#[cfg(not(windows))]
fn remove_device(_: Device) {}

/// RVC_TEST_GPU_HANG=<label>:<n>: the n-th call of that model on a GPU (0: its
/// loading) never returns, as after a driver fault. For testing the watchdog.
fn test_hang(label: &str, call: usize) -> bool {
    std::env::var("RVC_TEST_GPU_HANG").ok().is_some_and(|v| v.split(',').any(|s| s.split_once(':').is_some_and(|(l, n)| l == label && n.trim().parse() == Ok(call))))
}

fn hang_forever() -> ! {
    loop {
        std::thread::sleep(Duration::from_secs(3600));
    }
}

enum OwnedInput {
    F32(String, Vec<i64>, Vec<f32>),
    I64(String, Vec<i64>, Vec<i64>),
}

impl OwnedInput {
    fn of(i: &Input) -> Self {
        match i {
            Input::F32(n, s, d) => Self::F32(n.to_string(), s.clone(), d.to_vec()),
            Input::I64(n, s, d) => Self::I64(n.to_string(), s.clone(), d.to_vec()),
        }
    }

    fn view(&self) -> Input<'_> {
        match self {
            Self::F32(n, s, d) => Input::F32(n, s.clone(), d),
            Self::I64(n, s, d) => Input::I64(n, s.clone(), d),
        }
    }
}

struct Call {
    inputs: Vec<OwnedInput>,
    output: String,
    reply: mpsc::Sender<Result<Output>>,
}

/// A GPU session on its own thread, built and run there. The thread is never
/// joined: if the GPU hangs it stays blocked, holding its session, and the
/// caller has long moved on.
struct GpuSession {
    tx: mpsc::Sender<Call>,
}

impl GpuSession {
    fn start(label: &'static str, spec: &Spec, device: Device) -> Result<Self> {
        let (tx, rx) = mpsc::channel::<Call>();
        let (ready_tx, ready_rx) = mpsc::channel();
        let spec = spec.clone();
        std::thread::Builder::new()
            .name(format!("{label}-{device}"))
            .spawn(move || {
                if test_hang(label, 0) {
                    hang_forever();
                }
                let mut session = match build(&spec, device) {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                watch_device(device);
                let _ = ready_tx.send(Ok(()));
                for (n, call) in rx.into_iter().enumerate() {
                    if test_hang(label, n + 1) {
                        hang_forever();
                    }
                    let inputs: Vec<Input> = call.inputs.iter().map(OwnedInput::view).collect();
                    let reset = test_reset(label, n + 1);
                    let r = {
                        let _one_at_a_time = GPU_BUSY.lock().unwrap_or_else(|p| p.into_inner());
                        if let Some(TestReset::During(ms)) = reset {
                            std::thread::spawn(move || {
                                std::thread::sleep(Duration::from_millis(ms));
                                remove_device(device);
                            });
                        }
                        run_session(&mut session, false, &inputs, &call.output)
                    };
                    if reset == Some(TestReset::After) {
                        remove_device(device);
                    }
                    // a reset can also end a call without an error, its
                    // output then being stale buffers
                    let r = match gpu_reset(device) {
                        Some(code) => Err(anyhow!("{label} on {device}: the GPU was reset by its driver during the call (0x{code})")),
                        None => r,
                    };
                    let _ = call.reply.send(r);
                }
            })
            .context("cannot start a GPU thread")?;
        let deadline = gpu_deadline(true);
        match ready_rx.recv_timeout(deadline) {
            Ok(r) => r.map(|()| Self { tx }),
            Err(RecvTimeoutError::Timeout) => {
                let e = GpuStalled { label, device, seconds: deadline.as_secs_f64() };
                lose_gpu(&format!("loading {e}"));
                Err(e.into())
            }
            Err(RecvTimeoutError::Disconnected) => Err(anyhow!("loading {label} on {device}: the GPU thread died")),
        }
    }

    fn run(&self, label: &'static str, device: Device, inputs: &[Input], output: &str, deadline: Duration) -> Result<Output> {
        let (reply, answer) = mpsc::channel();
        let call = Call { inputs: inputs.iter().map(OwnedInput::of).collect(), output: output.to_string(), reply };
        self.tx.send(call).map_err(|_| anyhow!("{label} on {device}: the GPU thread is gone"))?;
        match answer.recv_timeout(deadline) {
            Ok(r) => r,
            Err(RecvTimeoutError::Timeout) => {
                let e = GpuStalled { label, device, seconds: deadline.as_secs_f64() };
                lose_gpu(&e.to_string());
                Err(e.into())
            }
            Err(RecvTimeoutError::Disconnected) => Err(anyhow!("{label} on {device}: the GPU thread died")),
        }
    }
}

enum Exec {
    Cpu(Session),
    Gpu(GpuSession),
}

/// The spec of a CPU session standing in for a GPU one: GPU specs carry few
/// threads, the CPU needs all it may use.
fn cpu_spec(spec: &Spec) -> Spec {
    Spec { threads: spec.threads.max(CPU_THREADS.load(Ordering::Relaxed)), ..spec.clone() }
}

fn make(label: &'static str, spec: &Spec, device: Device) -> Result<Exec> {
    if device.is_gpu() { Ok(Exec::Gpu(GpuSession::start(label, spec, device)?)) } else { Ok(Exec::Cpu(build(spec, device)?)) }
}

/// A session that falls back to the CPU (with a warning) if its GPU fails.
/// A failed call is repeated on a CPU copy of the model; after three failures
/// in a row, a missed deadline or a lost device the GPU session is given up
/// for good.
pub struct Model {
    pub label: &'static str,
    spec: Spec,
    device: Device,
    exec: Exec,
    fallback: bool,
    cpu: Option<Session>,
    failures: u32,
    /// Shapes of the first input the GPU has run (compiled) already.
    shapes: Vec<Vec<i64>>,
}

const GIVE_UP_AFTER: u32 = 3;

impl Model {
    pub fn load(label: &'static str, spec: Spec, device: Device) -> Result<Self> {
        if device.is_gpu() && gpu_lost() {
            return Self::load(label, cpu_spec(&spec), Device::CPU);
        }
        let exec = match make(label, &spec, device) {
            Ok(x) => x,
            Err(e) if device.is_gpu() => {
                crate::warn(&format!("{label}: {e:#}; continuing on the CPU"));
                return Self::load(label, cpu_spec(&spec), Device::CPU);
            }
            Err(e) => return Err(e),
        };
        Ok(Self { label, spec, device, exec, fallback: true, cpu: None, failures: 0, shapes: vec![] })
    }

    /// Like `load`, but errors instead of falling back to the CPU.
    pub fn load_strict(label: &'static str, spec: Spec, device: Device) -> Result<Self> {
        let exec = make(label, &spec, device)?;
        Ok(Self { label, spec, device, exec, fallback: false, cpu: None, failures: 0, shapes: vec![] })
    }

    pub fn device(&self) -> Device {
        self.device
    }

    fn try_run(&mut self, inputs: &[Input], output: &str) -> Result<Output> {
        match &mut self.exec {
            Exec::Cpu(s) => run_session(s, self.spec.shrink, inputs, output),
            Exec::Gpu(g) => {
                let shape = inputs.first().map(|i| match i {
                    Input::F32(_, s, _) | Input::I64(_, s, _) => s.clone(),
                });
                let shape = shape.unwrap_or_default();
                let new = !self.shapes.contains(&shape);
                let r = g.run(self.label, self.device, inputs, output, gpu_deadline(new));
                if new && r.is_ok() {
                    self.shapes.push(shape);
                }
                r
            }
        }
    }

    /// Run on the CPU from now on. The GPU session is not dropped here: it
    /// belongs to its thread, which may be stuck in the driver.
    fn switch_to_cpu(&mut self) -> Result<()> {
        let cpu = match self.cpu.take() {
            Some(s) => s,
            None => build(&cpu_spec(&self.spec), Device::CPU).context("CPU fallback")?,
        };
        crate::trace::line(&format!("{} moves from {} to the CPU", self.label, self.device));
        self.exec = Exec::Cpu(cpu);
        self.device = Device::CPU;
        self.spec = cpu_spec(&self.spec);
        Ok(())
    }

    pub fn run(&mut self, inputs: &[Input], output: &str) -> Result<Output> {
        if self.device.is_gpu() && self.fallback && gpu_lost() {
            self.switch_to_cpu()?;
        }
        match self.try_run(inputs, output) {
            Ok(o) => {
                self.failures = 0;
                Ok(o)
            }
            Err(e) if self.device.is_gpu() && self.fallback => {
                if e.downcast_ref::<GpuStalled>().is_some() || device_lost(&e) {
                    lose_gpu(&format!("{} failed on {}: {e:#}", self.label, self.device));
                    self.switch_to_cpu()?;
                    return self.try_run(inputs, output).map_err(|e| e.context(format!("{} inference failed", self.label)));
                }
                self.failures += 1;
                if self.cpu.is_none() {
                    crate::warn(&format!("{} failed on {}: {e:#}; this part runs on the CPU", self.label, self.device));
                    self.cpu = Some(build(&cpu_spec(&self.spec), Device::CPU).context("CPU fallback")?);
                }
                let out = run_session(self.cpu.as_mut().unwrap(), self.spec.shrink, inputs, output);
                if self.failures >= GIVE_UP_AFTER {
                    crate::warn(&format!("{} keeps failing on {}; switching it to the CPU", self.label, self.device));
                    self.switch_to_cpu()?;
                }
                out
            }
            Err(e) => Err(e.context(format!("{} inference failed", self.label))),
        }
    }
}

/// End the process now, without the normal exit: after a GPU hang a thread
/// is still blocked in the driver, and the DLLs' exit code could wait on the
/// same GPU. Everything has been written by the time this is called.
pub fn exit_now(code: u8) -> ! {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    crate::trace::line(&format!("exit {code} without unloading the GPU runtime"));
    #[cfg(windows)]
    unsafe {
        use windows::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
        let _ = TerminateProcess(GetCurrentProcess(), code as u32);
    }
    std::process::exit(code as i32)
}

fn run_session(session: &mut Session, shrink: bool, inputs: &[Input], output: &str) -> Result<Output> {
    let mut values: Vec<(std::borrow::Cow<'_, str>, ort::session::SessionInputValue<'_>)> = Vec::with_capacity(inputs.len());
    for i in inputs {
        match i {
            Input::F32(name, shape, data) => {
                let t = TensorRef::from_array_view((shape.clone(), *data)).map_err(|e| anyhow!("{e}"))?;
                values.push(((*name).into(), t.into()));
            }
            Input::I64(name, shape, data) => {
                let t = TensorRef::from_array_view((shape.clone(), *data)).map_err(|e| anyhow!("{e}"))?;
                values.push(((*name).into(), t.into()));
            }
        }
    }
    let ro = if shrink {
        let mut ro = ort::session::RunOptions::new().map_err(|e| anyhow!("{e}"))?;
        ro.set("memory.enable_memory_arena_shrinkage", "cpu:0").map_err(|e| anyhow!("{e}"))?;
        Some(ro)
    } else {
        None
    };
    let outputs = match &ro {
        Some(ro) => session.run_with_options(values, ro),
        None => session.run(values),
    }
    .map_err(|e| anyhow!("{e}"))?;
    let (shape, data) = outputs[output].try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?;
    Ok(Output { shape: shape.to_vec(), data: data.to_vec() })
}
