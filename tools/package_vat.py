"""Build the VAT plugin package of the engine (replaces Voicerary's offline engine).

    python tools/package_vat.py [--version 2.0.1] [--out dist] [--no-zip]
    python tools/package_vat.py --version 2.0.1 --sign     # signed VAT-Voicerary_2.0.1.exe

VAT installs an engine package by emptying %LOCALAPPDATA%\\virtual_audio_technician\\
plugins\\voicerary and extracting the package there with its bundled 7-Zip
("Install voicerary engine", or the download from Translation Tools), then runs
`voicerary_offline_processing.exe --input_json ... --model_folder <that>\\models`.
The voices (models.json + <name>.pth) are a separate package VAT extracts into
`models\\`, so the engine's own models live in `base\\`:

    voicerary_offline_processing.exe     the engine (rvc.exe under VAT's name)
    onnxruntime.dll  onnxruntime_providers_shared.dll  DirectML.dll
    base\\base.json  contentvec.onnx  rmvpe.onnx  fcpe.onnx
    base\\templates\\v2-48k|v2-40k|v2-32k\\   synthesizer graphs filled from a .pth

Unsigned builds are a .zip. With --sign (or SIGN_BUILD=true) the package is made
the way processing-api's build_standalone.py --sign makes Voicerary's, which is
what Translation Tools accepts and VAT downloads:
  1. every .exe/.dll is Authenticode-signed with the AWS KMS key (kms_signing.py,
     copied from processing-api: signtool /dg -> aws kms sign -> signtool /di ->
     RFC 3161 timestamp);
  2. the folder is packed into a 7-Zip console SFX, VAT-Voicerary_<version>.exe
     (7zCon.sfx stub + 7z archive), and that file is signed and verified too;
  3. the layout is checked as Translation Tools checks it on upload: the 7z
     archive starts where the stub's last PE section ends and the signature is
     the last thing in the file.
Extract with: VAT-Voicerary_<version>.exe -o<dir> -y   (or open it with 7-Zip)

The script prints the package's SHA-256.
"""
import argparse
import hashlib
import os
import shutil
import struct
import subprocess
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kms_signing import (  # noqa: E402
    DEFAULT_AWS_CLI_PATH,
    DEFAULT_AWS_REGION,
    DEFAULT_KMS_KEY_ID,
    DEFAULT_TIMESTAMP_URL,
    SigningConfig,
    sign_all_binaries,
    sign_package,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = "voicerary_offline_processing.exe"
RUNTIME = ["onnxruntime.dll", "onnxruntime_providers_shared.dll", "DirectML.dll"]
BASE = ["base.json", "contentvec.onnx", "rmvpe.onnx", "fcpe.onnx"]
TEMPLATE_FILES = ["template.json", "encoder.onnx", "decoder.onnx"]

DEFAULT_CERT_PATH = os.path.join(ROOT, "tools", "certs", "WTBTS-code-signing.crt")
DEFAULT_SEVENZIP_DIR = r"C:\Program Files\7-Zip"
# Console SFX module: extracts without any UI, so VAT can run it headless.
SFX_MODULE_NAME = "7zCon.sfx"
SEVENZIP_SIGNATURE = b"7z\xbc\xaf\x27\x1c"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_sevenzip(sevenzip_dir):
    """(7z.exe, SFX module) inside sevenzip_dir; exit if missing."""
    seven_zip = os.path.join(sevenzip_dir, "7z.exe")
    sfx_module = os.path.join(sevenzip_dir, SFX_MODULE_NAME)
    missing = [p for p in (seven_zip, sfx_module) if not os.path.isfile(p)]
    if missing:
        sys.exit(f"7-Zip is required for the signed .exe package, not found: {', '.join(missing)}\n"
                 "Install 7-Zip or point --sevenzip-dir / SEVENZIP_DIR at it.")
    return seven_zip, sfx_module


def create_zip(stage, archive):
    # files at the archive root: VAT extracts them straight into plugins\voicerary
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as z:
        for dirpath, _, files in os.walk(stage):
            for f in sorted(files):
                full = os.path.join(dirpath, f)
                z.write(full, os.path.relpath(full, stage).replace(os.sep, "/"))


def create_sfx(stage, exe_path, seven_zip, sfx_module):
    """The SFX stub followed by a plain 7z archive of the folder, as in
    build_standalone.py: signing the .exe afterwards covers the archive too."""
    archive = os.path.splitext(exe_path)[0] + ".7z"
    # '7z a' appends to an existing archive, so always start from scratch
    if os.path.exists(archive):
        os.remove(archive)
    try:
        subprocess.run([seven_zip, "a", "-t7z", "-mx=9", "-mmt=on", "-bso0", "-bsp0", archive, "."],
                       cwd=stage, check=True)
        with open(exe_path, "wb") as dst:
            for part in (sfx_module, archive):
                with open(part, "rb") as src:
                    shutil.copyfileobj(src, dst, 1 << 20)
    finally:
        if os.path.exists(archive):
            os.remove(archive)


def check_layout(path):
    """What Translation Tools' parse_pe_layout() requires of an upload."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        h = f.read(64 * 1024)
        (pe,) = struct.unpack_from("<I", h, 0x3C)
        assert h[:2] == b"MZ" and h[pe:pe + 4] == b"PE\0\0", "not a PE file"
        coff = pe + 4
        count, opt_size = struct.unpack_from("<H12xH", h, coff + 2)
        opt = coff + 20
        (magic,) = struct.unpack_from("<H", h, opt)
        dirs = opt + (96 if magic == 0x10B else 112)
        cert_off, cert_size = struct.unpack_from("<II", h, dirs + 4 * 8)
        assert cert_off and cert_size, "no certificate table"
        assert cert_off + cert_size == size, "data after the signature"
        payload = 0
        for i in range(count):
            raw_size, raw_pointer = struct.unpack_from("<II", h, opt + opt_size + i * 40 + 16)
            payload = max(payload, raw_pointer + raw_size)
        f.seek(payload)
        assert f.read(6) == SEVENZIP_SIGNATURE, "the 7z archive does not start right after the stub"
    print(f"layout:  archive at {payload}, signature {cert_size} bytes at the end")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default="2.0.1", help="plugin version, x.y.z (Translation Tools and VAT's plugins.json)")
    ap.add_argument("--out", default=os.path.join(ROOT, "dist"))
    ap.add_argument("--no-zip", action="store_true", help="only lay out the folder")
    sg = ap.add_argument_group("signing (same options and variables as build_standalone.py)")
    sg.add_argument("--sign", action="store_true", default=os.environ.get("SIGN_BUILD", "").lower() == "true",
                    help="sign every .exe/.dll, pack a self-extracting .exe instead of the .zip and sign it too")
    sg.add_argument("--cert-path", default=os.environ.get("SIGN_CERT_PATH", DEFAULT_CERT_PATH),
                    help="public code-signing certificate (tools/Get-DeliverCodeSignCert.ps1 downloads it)")
    sg.add_argument("--kms-key-id", default=os.environ.get("SIGN_KMS_KEY_ID", DEFAULT_KMS_KEY_ID))
    sg.add_argument("--aws-region", default=os.environ.get("SIGN_AWS_REGION", DEFAULT_AWS_REGION))
    sg.add_argument("--aws-cli-path", default=os.environ.get("SIGN_AWS_CLI_PATH", DEFAULT_AWS_CLI_PATH))
    sg.add_argument("--signtool-path", default=os.environ.get("SIGN_SIGNTOOL_PATH", ""),
                    help="signtool.exe (default: the latest Windows SDK)")
    sg.add_argument("--sevenzip-dir", default=os.environ.get("SEVENZIP_DIR", DEFAULT_SEVENZIP_DIR))
    sg.add_argument("--timestamp-url", default=os.environ.get("SIGN_TIMESTAMP_URL", DEFAULT_TIMESTAMP_URL))
    args = ap.parse_args()

    seven_zip = sfx_module = config = None
    if args.sign:
        seven_zip, sfx_module = find_sevenzip(args.sevenzip_dir)
        config = SigningConfig(cert_path=args.cert_path, signtool_path=args.signtool_path,
                               aws_cli_path=args.aws_cli_path, kms_key_id=args.kms_key_id,
                               aws_region=args.aws_region, timestamp_url=args.timestamp_url)
        config.resolved().validate()

    name = f"VAT-Voicerary_{args.version}"
    stage = os.path.join(args.out, name)
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(os.path.join(stage, "base", "templates"))
    shutil.copy2(os.path.join(ROOT, "target", "release", "rvc.exe"), os.path.join(stage, EXE))
    for f in RUNTIME:
        shutil.copy2(os.path.join(ROOT, "runtime", f), os.path.join(stage, f))
    for f in BASE:
        shutil.copy2(os.path.join(ROOT, "models", f), os.path.join(stage, "base", f))
    tdir = os.path.join(ROOT, "models", "templates")
    for arch in sorted(os.listdir(tdir)):
        if not os.path.isfile(os.path.join(tdir, arch, "template.json")):
            continue
        os.makedirs(os.path.join(stage, "base", "templates", arch))
        for f in TEMPLATE_FILES:
            shutil.copy2(os.path.join(tdir, arch, f), os.path.join(stage, "base", "templates", arch, f))
    shutil.copy2(os.path.join(ROOT, "THIRD_PARTY_NOTICES.md"), os.path.join(stage, "THIRD_PARTY_NOTICES.md"))
    with open(os.path.join(stage, "VERSION.txt"), "w", encoding="utf-8") as f:
        f.write(f"rvc engine for VAT, plugin version {args.version}\n")
    print(f"folder: {stage}")
    if args.no_zip:
        return

    if config:
        # after the layout (nothing gets deleted later), before packing
        sign_all_binaries(stage, config)
        package = os.path.join(args.out, name + ".exe")
        print(f"packing {os.path.basename(package)} ...")
        create_sfx(stage, package, seven_zip, sfx_module)
        sign_package(package, config)
        check_layout(package)
    else:
        package = os.path.join(args.out, name + ".zip")
        create_zip(stage, package)
    size = os.path.getsize(package)
    print(f"package: {package} ({size / 1e6:.0f} MB)")
    print(f"sha256:  {sha256(package)}")


if __name__ == "__main__":
    main()
