//! PyTorch checkpoints (`torch.save` zip archives) without PyTorch.
//!
//! A checkpoint is a zip file (stored, not compressed) with `<root>/data.pkl`,
//! a pickle of the saved object in which every tensor storage is a persistent
//! id pointing at the raw little-endian bytes in `<root>/data/<key>`. The
//! unpickler here knows the opcodes and the few globals `torch.save` emits
//! (`_rebuild_tensor_v2`, `OrderedDict`, the storage types); anything else
//! stays an inert value and is never executed.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail, ensure};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F16,
    BF16,
    F32,
    F64,
}

impl DType {
    fn size(self) -> usize {
        match self {
            DType::F16 | DType::BF16 => 2,
            DType::F32 => 4,
            DType::F64 => 8,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorRef {
    pub dtype: DType,
    pub storage: String,
    /// In elements.
    pub offset: usize,
    pub shape: Vec<usize>,
    pub stride: Vec<usize>,
}

#[derive(Clone, Debug)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes,
    List(Vec<Value>),
    Tuple(Vec<Value>),
    Dict(Vec<(Value, Value)>),
    Global(String, String),
    Storage(DType, String),
    Tensor(TensorRef),
    /// A call the unpickler does not interpret (kept for completeness).
    Object,
}

impl Value {
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Dict(items) => items.iter().find(|(k, _)| matches!(k, Value::Str(s) if s == key)).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(i) => Some(*i),
            Value::Bool(b) => Some(*b as i64),
            _ => None,
        }
    }

    /// Plain data as JSON (tensors and unknown objects become null).
    pub fn to_json(&self) -> serde_json::Value {
        use serde_json::Value as J;
        match self {
            Value::Bool(b) => J::Bool(*b),
            Value::Int(i) => J::from(*i),
            Value::Float(f) => J::from(*f),
            Value::Str(s) => J::String(s.clone()),
            Value::List(v) | Value::Tuple(v) => J::Array(v.iter().map(Value::to_json).collect()),
            _ => J::Null,
        }
    }
}

struct Entry {
    data_offset: u64,
    size: u64,
}

pub struct Checkpoint {
    path: PathBuf,
    entries: HashMap<String, Entry>,
    root: String,
    pub value: Value,
}

fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}

fn u64_at(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

/// The zip central directory: name -> (data offset, size) of stored entries.
fn read_zip(f: &mut File) -> Result<HashMap<String, Entry>> {
    let len = f.seek(SeekFrom::End(0))?;
    let tail_len = len.min(65_557) as usize;
    let mut tail = vec![0u8; tail_len];
    f.seek(SeekFrom::Start(len - tail_len as u64))?;
    f.read_exact(&mut tail)?;
    let eocd = (0..=tail_len.saturating_sub(22)).rev().find(|&i| u32_at(&tail, i) == 0x0605_4b50).ok_or_else(|| anyhow!("not a zip archive"))?;
    let mut count = u16_at(&tail, eocd + 10) as u64;
    let mut cd_size = u32_at(&tail, eocd + 12) as u64;
    let mut cd_offset = u32_at(&tail, eocd + 16) as u64;
    if (count == 0xFFFF || cd_offset == 0xFFFF_FFFF) && eocd >= 20 && u32_at(&tail, eocd - 20) == 0x0706_4b50 {
        let at = u64_at(&tail, eocd - 20 + 8);
        let mut rec = [0u8; 56];
        f.seek(SeekFrom::Start(at))?;
        f.read_exact(&mut rec)?;
        ensure!(u32_at(&rec, 0) == 0x0606_4b50, "corrupt zip64 directory");
        count = u64_at(&rec, 32);
        cd_size = u64_at(&rec, 40);
        cd_offset = u64_at(&rec, 48);
    }
    ensure!(cd_offset + cd_size <= len, "corrupt zip directory");
    let mut cd = vec![0u8; cd_size as usize];
    f.seek(SeekFrom::Start(cd_offset))?;
    f.read_exact(&mut cd)?;
    let mut entries = HashMap::new();
    let mut p = 0usize;
    for _ in 0..count {
        ensure!(p + 46 <= cd.len() && u32_at(&cd, p) == 0x0201_4b50, "corrupt zip directory");
        let method = u16_at(&cd, p + 10);
        let mut csize = u32_at(&cd, p + 20) as u64;
        let mut usize_ = u32_at(&cd, p + 24) as u64;
        let (n, m, k) = (u16_at(&cd, p + 28) as usize, u16_at(&cd, p + 30) as usize, u16_at(&cd, p + 32) as usize);
        let mut local = u32_at(&cd, p + 42) as u64;
        ensure!(p + 46 + n + m + k <= cd.len(), "corrupt zip directory");
        let name = String::from_utf8_lossy(&cd[p + 46..p + 46 + n]).into_owned();
        // zip64 extra field: the 64-bit values of the fields set to 0xFFFFFFFF
        let extra = &cd[p + 46 + n..p + 46 + n + m];
        let mut e = 0;
        while e + 4 <= extra.len() {
            let (id, sz) = (u16_at(extra, e), u16_at(extra, e + 2) as usize);
            if id == 1 {
                let mut q = e + 4;
                for field in [&mut usize_, &mut csize, &mut local] {
                    if *field == 0xFFFF_FFFF && q + 8 <= e + 4 + sz {
                        *field = u64_at(extra, q);
                        q += 8;
                    }
                }
            }
            e += 4 + sz;
        }
        p += 46 + n + m + k;
        if method != 0 {
            bail!("compressed entry {name} (PyTorch checkpoints are stored uncompressed)");
        }
        let mut lh = [0u8; 30];
        f.seek(SeekFrom::Start(local))?;
        f.read_exact(&mut lh)?;
        ensure!(u32_at(&lh, 0) == 0x0403_4b50, "corrupt zip entry {name}");
        let data_offset = local + 30 + u16_at(&lh, 26) as u64 + u16_at(&lh, 28) as u64;
        ensure!(data_offset + csize <= len, "truncated zip entry {name}");
        entries.insert(name, Entry { data_offset, size: csize });
    }
    Ok(entries)
}

impl Checkpoint {
    pub fn open(path: &Path) -> Result<Self> {
        let mut f = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic).context("file is empty")?;
        if magic != *b"PK\x03\x04" {
            bail!("not a PyTorch zip checkpoint (saved by PyTorch older than 1.6?)");
        }
        let entries = read_zip(&mut f)?;
        let pkl = entries.keys().find(|k| k.ends_with("/data.pkl") || *k == "data.pkl").cloned().ok_or_else(|| anyhow!("no data.pkl in the checkpoint"))?;
        let root = pkl.strip_suffix("data.pkl").unwrap_or("").to_string();
        if let Some(e) = entries.get(&format!("{root}byteorder")) {
            let mut b = vec![0u8; e.size.min(16) as usize];
            f.seek(SeekFrom::Start(e.data_offset))?;
            f.read_exact(&mut b)?;
            ensure!(b == b"little", "big-endian checkpoints are not supported");
        }
        let e = &entries[&pkl];
        let mut data = vec![0u8; e.size as usize];
        f.seek(SeekFrom::Start(e.data_offset))?;
        f.read_exact(&mut data)?;
        let value = Unpickler::new(&data).run().context("cannot read the checkpoint")?;
        Ok(Self { path: path.to_path_buf(), entries, root, value })
    }

    /// A tensor as float32, row-major.
    pub fn tensor_f32(&self, t: &TensorRef) -> Result<Vec<f32>> {
        let numel: usize = t.shape.iter().product();
        let mut expect = 1usize;
        for (d, s) in t.shape.iter().zip(&t.stride).rev() {
            ensure!(*d == 1 || *s == expect, "non-contiguous tensor in the checkpoint");
            expect *= d;
        }
        let e = self.entries.get(&format!("{}data/{}", self.root, t.storage)).ok_or_else(|| anyhow!("missing tensor storage {}", t.storage))?;
        let es = t.dtype.size();
        let start = t.offset as u64 * es as u64;
        ensure!(start + (numel * es) as u64 <= e.size, "tensor storage {} is truncated", t.storage);
        let mut raw = vec![0u8; numel * es];
        let mut f = File::open(&self.path)?;
        f.seek(SeekFrom::Start(e.data_offset + start))?;
        f.read_exact(&mut raw)?;
        Ok(match t.dtype {
            DType::F16 => raw.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            DType::BF16 => raw.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
            DType::F32 => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            DType::F64 => raw.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
        })
    }
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = match exp {
        0 if mant == 0 => sign,
        0 => {
            // subnormal: normalise
            let mut e = 127 - 15 + 1;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
        0x1f => sign | 0x7f80_0000 | (mant << 13),
        _ => sign | ((exp + 127 - 15) << 23) | (mant << 13),
    };
    f32::from_bits(bits)
}

struct Unpickler<'a> {
    data: &'a [u8],
    pos: usize,
    stack: Vec<Value>,
    marks: Vec<usize>,
    memo: HashMap<u32, Value>,
}

impl<'a> Unpickler<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, stack: vec![], marks: vec![], memo: HashMap::new() }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(self.pos + n <= self.data.len(), "truncated pickle");
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn line(&mut self) -> Result<String> {
        let start = self.pos;
        while self.pos < self.data.len() && self.data[self.pos] != b'\n' {
            self.pos += 1;
        }
        ensure!(self.pos < self.data.len(), "truncated pickle");
        let s = String::from_utf8_lossy(&self.data[start..self.pos]).into_owned();
        self.pos += 1;
        Ok(s)
    }

    fn pop(&mut self) -> Result<Value> {
        self.stack.pop().ok_or_else(|| anyhow!("pickle stack underflow"))
    }

    fn pop_mark(&mut self) -> Result<Vec<Value>> {
        let m = self.marks.pop().ok_or_else(|| anyhow!("pickle mark missing"))?;
        ensure!(m <= self.stack.len(), "corrupt pickle");
        Ok(self.stack.split_off(m))
    }

    fn top(&mut self) -> Result<&mut Value> {
        self.stack.last_mut().ok_or_else(|| anyhow!("pickle stack underflow"))
    }

    fn str(&mut self, n: usize) -> Result<()> {
        let s = String::from_utf8(self.take(n)?.to_vec()).context("invalid UTF-8 in pickle")?;
        self.stack.push(Value::Str(s));
        Ok(())
    }

    fn run(mut self) -> Result<Value> {
        loop {
            let op = self.u8()?;
            match op {
                0x80 => {
                    self.u8()?;
                } // PROTO
                0x95 => {
                    self.take(8)?;
                } // FRAME
                b'.' => return self.pop(),
                b'(' => self.marks.push(self.stack.len()),
                b'N' => self.stack.push(Value::None),
                0x88 => self.stack.push(Value::Bool(true)),
                0x89 => self.stack.push(Value::Bool(false)),
                b'J' => {
                    let v = i32::from_le_bytes(self.take(4)?.try_into().unwrap());
                    self.stack.push(Value::Int(v as i64));
                }
                b'K' => {
                    let v = self.u8()?;
                    self.stack.push(Value::Int(v as i64));
                }
                b'M' => {
                    let b = self.take(2)?;
                    self.stack.push(Value::Int(u16::from_le_bytes([b[0], b[1]]) as i64));
                }
                0x8a => {
                    // LONG1: little-endian two's complement
                    let n = self.u8()? as usize;
                    let b = self.take(n)?;
                    ensure!(n <= 8, "integer too large in pickle");
                    let mut v: i64 = 0;
                    for (i, &x) in b.iter().enumerate() {
                        v |= (x as i64) << (8 * i);
                    }
                    if n > 0 && n < 8 && b[n - 1] & 0x80 != 0 {
                        v -= 1i64 << (8 * n);
                    }
                    self.stack.push(Value::Int(v));
                }
                b'I' => {
                    let l = self.line()?;
                    self.stack.push(match l.as_str() {
                        "00" => Value::Bool(false),
                        "01" => Value::Bool(true),
                        s => Value::Int(s.parse().context("bad INT in pickle")?),
                    });
                }
                b'G' => {
                    let v = f64::from_be_bytes(self.take(8)?.try_into().unwrap());
                    self.stack.push(Value::Float(v));
                }
                b'X' => {
                    let n = self.u32()? as usize;
                    self.str(n)?;
                }
                0x8c => {
                    let n = self.u8()? as usize;
                    self.str(n)?;
                }
                0x8d => {
                    let n = u64::from_le_bytes(self.take(8)?.try_into().unwrap()) as usize;
                    self.str(n)?;
                }
                b'C' => {
                    let n = self.u8()? as usize;
                    self.take(n)?;
                    self.stack.push(Value::Bytes);
                }
                b'B' => {
                    let n = self.u32()? as usize;
                    self.take(n)?;
                    self.stack.push(Value::Bytes);
                }
                b')' => self.stack.push(Value::Tuple(vec![])),
                b't' => {
                    let items = self.pop_mark()?;
                    self.stack.push(Value::Tuple(items));
                }
                0x85..=0x87 => {
                    let n = (op - 0x84) as usize;
                    ensure!(self.stack.len() >= n, "pickle stack underflow");
                    let items = self.stack.split_off(self.stack.len() - n);
                    self.stack.push(Value::Tuple(items));
                }
                b']' => self.stack.push(Value::List(vec![])),
                b'l' => {
                    let items = self.pop_mark()?;
                    self.stack.push(Value::List(items));
                }
                b'a' => {
                    let v = self.pop()?;
                    match self.top()? {
                        Value::List(l) => l.push(v),
                        _ => bail!("APPEND to a non-list"),
                    }
                }
                b'e' => {
                    let items = self.pop_mark()?;
                    match self.top()? {
                        Value::List(l) => l.extend(items),
                        _ => bail!("APPENDS to a non-list"),
                    }
                }
                b'}' => self.stack.push(Value::Dict(vec![])),
                b'd' => {
                    let items = self.pop_mark()?;
                    let mut it = items.into_iter();
                    let mut d = vec![];
                    while let (Some(k), Some(v)) = (it.next(), it.next()) {
                        d.push((k, v));
                    }
                    self.stack.push(Value::Dict(d));
                }
                b's' => {
                    let v = self.pop()?;
                    let k = self.pop()?;
                    match self.top()? {
                        Value::Dict(d) => d.push((k, v)),
                        _ => bail!("SETITEM on a non-dict"),
                    }
                }
                b'u' => {
                    let items = self.pop_mark()?;
                    match self.top()? {
                        Value::Dict(d) => {
                            let mut it = items.into_iter();
                            while let (Some(k), Some(v)) = (it.next(), it.next()) {
                                d.push((k, v));
                            }
                        }
                        _ => bail!("SETITEMS on a non-dict"),
                    }
                }
                b'q' => {
                    let i = self.u8()? as u32;
                    let v = self.top()?.clone();
                    self.memo.insert(i, v);
                }
                b'r' => {
                    let i = self.u32()?;
                    let v = self.top()?.clone();
                    self.memo.insert(i, v);
                }
                0x94 => {
                    let i = self.memo.len() as u32;
                    let v = self.top()?.clone();
                    self.memo.insert(i, v);
                }
                b'h' => {
                    let i = self.u8()? as u32;
                    let v = self.memo.get(&i).cloned().ok_or_else(|| anyhow!("bad memo reference"))?;
                    self.stack.push(v);
                }
                b'j' => {
                    let i = self.u32()?;
                    let v = self.memo.get(&i).cloned().ok_or_else(|| anyhow!("bad memo reference"))?;
                    self.stack.push(v);
                }
                b'c' => {
                    let module = self.line()?;
                    let name = self.line()?;
                    self.stack.push(Value::Global(module, name));
                }
                0x93 => {
                    let name = self.pop()?;
                    let module = self.pop()?;
                    match (module, name) {
                        (Value::Str(m), Value::Str(n)) => self.stack.push(Value::Global(m, n)),
                        _ => bail!("bad STACK_GLOBAL"),
                    }
                }
                b'Q' => {
                    let pid = self.pop()?;
                    self.stack.push(persistent(pid)?);
                }
                b'R' => {
                    let args = self.pop()?;
                    let f = self.pop()?;
                    self.stack.push(reduce(f, args)?);
                }
                0x81 => {
                    self.pop()?;
                    self.pop()?;
                    self.stack.push(Value::Object);
                }
                b'b' => {
                    // BUILD: object state; nothing torch.save emits needs it
                    self.pop()?;
                }
                b'0' => {
                    self.pop()?;
                }
                b'1' => {
                    self.pop_mark()?;
                }
                b'2' => {
                    let v = self.top()?.clone();
                    self.stack.push(v);
                }
                _ => bail!("unsupported pickle opcode 0x{op:02x}"),
            }
        }
    }
}

/// ('storage', torch.HalfStorage, key, location, numel)
fn persistent(pid: Value) -> Result<Value> {
    let Value::Tuple(t) = pid else { bail!("unexpected persistent id") };
    match t.as_slice() {
        [Value::Str(kind), Value::Global(_, ty), Value::Str(key), ..] if kind == "storage" => {
            let dtype = match ty.as_str() {
                "HalfStorage" => DType::F16,
                "BFloat16Storage" => DType::BF16,
                "FloatStorage" => DType::F32,
                "DoubleStorage" => DType::F64,
                other => bail!("unsupported tensor type {other}"),
            };
            Ok(Value::Storage(dtype, key.clone()))
        }
        _ => bail!("unexpected persistent id"),
    }
}

fn usizes(v: &Value) -> Result<Vec<usize>> {
    match v {
        Value::Tuple(items) | Value::List(items) => items.iter().map(|x| x.as_i64().filter(|&i| i >= 0).map(|i| i as usize).ok_or_else(|| anyhow!("bad tensor shape"))).collect(),
        _ => bail!("bad tensor shape"),
    }
}

fn reduce(f: Value, args: Value) -> Result<Value> {
    let Value::Global(module, name) = &f else { return Ok(Value::Object) };
    let args = match args {
        Value::Tuple(a) => a,
        _ => return Ok(Value::Object),
    };
    Ok(match (module.as_str(), name.as_str()) {
        ("torch._utils", "_rebuild_tensor_v2") | ("torch._utils", "_rebuild_tensor") => {
            let [Value::Storage(dtype, key), offset, shape, stride, ..] = args.as_slice() else { bail!("unexpected tensor record") };
            Value::Tensor(TensorRef {
                dtype: *dtype,
                storage: key.clone(),
                offset: offset.as_i64().unwrap_or(0) as usize,
                shape: usizes(shape)?,
                stride: usizes(stride)?,
            })
        }
        ("torch._utils", "_rebuild_parameter") => args.into_iter().next().unwrap_or(Value::None),
        ("collections", "OrderedDict") => Value::Dict(vec![]),
        _ => Value::Object,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert_eq!(f16_to_f32(0x0001), 5.960_464_5e-8);
        assert_eq!(f16_to_f32(0x8000), -0.0);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
    }
}
