from __future__ import annotations

"""
AWS KMS code signing for Windows binaries.

Performs Authenticode signing of .exe and .dll files using a private key
stored in AWS KMS. The certificate's public part is provided locally; the
private key never leaves KMS. This mirrors the four-phase flow used by
Invoke-KmsSign.ps1 in the Electron build:

  1. signtool sign /dg ...    -> generate .dig digest file
  2. aws kms sign ...         -> sign digest with KMS key
  3. signtool sign /di ...    -> ingest signed digest back into the binary
  4. signtool timestamp ...   -> RFC 3161 timestamp from DigiCert

Public API:
  - SigningConfig              : dataclass holding all signing parameters
  - sign_file(path, config)    : sign a single binary
  - sign_all_binaries(dir, cfg): sign every .exe/.dll under a directory
  - sign_package(path, config) : sign and verify one standalone file
                                 (e.g. a self-extracting release .exe)
  - verify_file(path, config)  : signtool verify /pa (chain + timestamp)
  - find_binaries(dir)         : list signable binaries under a directory
  - discover_signtool(fallback): find latest installed signtool.exe
"""

import os
import re
import subprocess
import sys
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_KMS_KEY_ID = 'alias/platform-services-code-signer-deliver'
DEFAULT_AWS_REGION = 'us-east-1'
DEFAULT_AWS_CLI_PATH = r'C:\Program Files\Amazon\AWSCLIV2\aws.exe'
DEFAULT_SIGNTOOL_FALLBACK = (
    r'C:\Program Files (x86)\Windows Kits\10\bin\10.0.22621.0\x64\signtool.exe'
)
DEFAULT_TIMESTAMP_URL = 'http://timestamp.digicert.com'


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class SigningConfig:
    """All parameters needed for KMS-backed Authenticode signing.

    cert_path is required (no sensible default — it's project-specific).
    Other fields default to the values used by the Electron build so most
    callers only need to set cert_path.
    """
    cert_path: str
    signtool_path: str = ''
    aws_cli_path: str = DEFAULT_AWS_CLI_PATH
    kms_key_id: str = DEFAULT_KMS_KEY_ID
    aws_region: str = DEFAULT_AWS_REGION
    timestamp_url: str = DEFAULT_TIMESTAMP_URL

    # Lowercase basenames to skip during sign_all_binaries (e.g. files that
    # are already signed by Microsoft and we don't want to re-sign).
    skip_patterns: tuple[str, ...] = field(default_factory=tuple)

    def resolved(self) -> 'SigningConfig':
        """Return a copy with empty fields filled in by auto-discovery.

        Currently this only resolves signtool_path. Useful so callers can
        pass an empty signtool_path and get the latest installed SDK.
        """
        signtool = self.signtool_path or discover_signtool(DEFAULT_SIGNTOOL_FALLBACK)
        return SigningConfig(
            cert_path=os.path.abspath(self.cert_path),
            signtool_path=signtool,
            aws_cli_path=self.aws_cli_path,
            kms_key_id=self.kms_key_id,
            aws_region=self.aws_region,
            timestamp_url=self.timestamp_url,
            skip_patterns=self.skip_patterns,
        )

    def validate(self) -> None:
        """Raise RuntimeError if any required tool/file is missing."""
        missing = []
        if not os.path.isfile(self.signtool_path):
            missing.append(f"signtool.exe not found at {self.signtool_path}")
        if not os.path.isfile(self.aws_cli_path):
            missing.append(f"aws.exe not found at {self.aws_cli_path}")
        if not os.path.isfile(self.cert_path):
            missing.append(f"certificate not found at {self.cert_path}")
        if missing:
            raise RuntimeError(
                "Cannot sign: missing prerequisites:\n  - " + "\n  - ".join(missing)
            )


# ---------------------------------------------------------------------------
# signtool discovery
# ---------------------------------------------------------------------------

def discover_signtool(fallback: str = DEFAULT_SIGNTOOL_FALLBACK) -> str:
    """Find signtool.exe in the latest installed Windows 10/11 SDK.
    Falls back to the provided path if auto-discovery fails."""
    sdk_root = r'C:\Program Files (x86)\Windows Kits\10\bin'
    if os.path.isdir(sdk_root):
        # Versioned subdirectories look like 10.0.22621.0
        candidates = []
        for name in os.listdir(sdk_root):
            full = os.path.join(sdk_root, name, 'x64', 'signtool.exe')
            if re.match(r'^\d+\.\d+\.\d+\.\d+$', name) and os.path.isfile(full):
                # Sort by tuple of integers so 10.0.22621.0 > 10.0.19041.0
                version_tuple = tuple(int(x) for x in name.split('.'))
                candidates.append((version_tuple, full))
        if candidates:
            candidates.sort(reverse=True)
            return candidates[0][1]
    return fallback


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _run(cmd: list[str], *, capture_output: bool = True, check: bool = True,
         cwd: str | None = None) -> subprocess.CompletedProcess:
    """Run an external command with consistent error handling.
    Uses shell=False and a list argv so paths with spaces are safe."""
    return subprocess.run(
        cmd,
        capture_output=capture_output,
        text=True,
        check=check,
        cwd=cwd,
    )


def _command_error(title: str, e: subprocess.CalledProcessError) -> RuntimeError:
    """Wrap a failed tool invocation, surfacing its output for diagnosis."""
    return RuntimeError(
        f"{title}\n"
        f"  command: {' '.join(e.cmd)}\n"
        f"  exit code: {e.returncode}\n"
        f"  stdout: {e.stdout or '(empty)'}\n"
        f"  stderr: {e.stderr or '(empty)'}"
    )


# ---------------------------------------------------------------------------
# Signing — the four-phase flow
# ---------------------------------------------------------------------------

def sign_file(file_path: str, config: SigningConfig) -> None:
    """Sign a single binary using AWS KMS + signtool, in four phases.

    Mirrors Invoke-KmsSign.ps1 exactly so the resulting Authenticode
    signature is identical to what the Electron build produces.

    The caller is responsible for ensuring config.validate() has been called
    (sign_all_binaries does this automatically). For ad-hoc single-file
    signing, call config.resolved().validate() before this function.
    """
    file_dir = os.path.dirname(os.path.abspath(file_path))
    file_name = os.path.basename(file_path)
    dig_path = os.path.join(file_dir, f'{file_name}.dig')
    dig_signed_path = os.path.join(file_dir, f'{file_name}.dig.signed')
    # /dg also writes the unsigned PKCS7 here; without cleanup it would end
    # up next to every binary and inside the release package.
    p7u_path = os.path.join(file_dir, f'{file_name}.p7u')

    try:
        # ─── Phase 1: generate digest (signtool /dg) ─────────────────────
        # /dg <dir>          : write digest to <dir>\<filename>.dig
        # /fd sha256         : SHA-256 file digest (matches KMS algorithm)
        # /f <cert>          : public certificate (the private key lives in KMS)
        # The PowerShell script passes $ExecutablePath as the /dg directory
        # and $ExecutablePath\$AppName as the file. We replicate that here.
        _run([
            config.signtool_path,
            'sign',
            '/dg', file_dir,
            '/fd', 'sha256',
            '/f', config.cert_path,
            file_path,
        ])

        # ─── Phase 2: KMS sign the digest ────────────────────────────────
        if not os.path.isfile(dig_path):
            raise RuntimeError(
                f"signtool did not produce digest file: {dig_path}"
            )
        with open(dig_path, 'r', encoding='utf-8') as f:
            digest_b64 = f.read().strip()

        kms_result = _run([
            config.aws_cli_path,
            'kms', 'sign',
            '--message', digest_b64,
            '--message-type', 'DIGEST',
            '--signing-algorithm', 'RSASSA_PKCS1_V1_5_SHA_256',
            '--key-id', config.kms_key_id,
            '--output', 'text',
            '--query', 'Signature',
            '--region', config.aws_region,
        ])

        signed_digest = kms_result.stdout.strip()
        if not signed_digest:
            raise RuntimeError(
                f"AWS KMS returned empty signature for {file_name}\n"
                f"stderr: {kms_result.stderr}"
            )

        # The PowerShell script uses Set-Content which writes the value
        # followed by a CRLF on Windows. signtool /di does not care about
        # trailing whitespace, but we keep the format identical to be safe.
        with open(dig_signed_path, 'w', encoding='utf-8', newline='') as f:
            f.write(signed_digest)
            f.write('\r\n')

        # ─── Phase 3: ingest signed digest back into the binary ──────────
        # /di <dir> looks for <dir>\<filename>.dig.signed and embeds it.
        # The trailing backslash on the directory is required by signtool.
        di_dir = file_dir + os.sep
        _run([
            config.signtool_path,
            'sign',
            '/di', di_dir,
            file_path,
        ])

        # ─── Phase 4: RFC 3161 timestamp ─────────────────────────────────
        # Without this the signature would expire when the certificate does.
        # /tr  : timestamp server URL
        # /td  : timestamp digest algorithm (must match /fd)
        _run([
            config.signtool_path,
            'timestamp',
            '/tr', config.timestamp_url,
            '/td', 'sha256',
            file_path,
        ])

    except subprocess.CalledProcessError as e:
        # Surface signtool / aws output so the user can diagnose failures.
        raise _command_error(f"Signing failed for {file_path}", e) from e
    finally:
        # Clean up digest scratch files regardless of success/failure
        for p in (dig_path, dig_signed_path, p7u_path):
            try:
                if os.path.isfile(p):
                    os.remove(p)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Bulk signing
# ---------------------------------------------------------------------------

def find_binaries(root_dir: str, skip_patterns: tuple[str, ...] = ()) -> list[str]:
    """Recursively collect every .exe and .dll under root_dir.

    skip_patterns: lowercase basenames to exclude (exact match).
    """
    found: list[str] = []
    for dirpath, _dirs, files in os.walk(root_dir):
        for name in files:
            lower = name.lower()
            if lower.endswith('.exe') or lower.endswith('.dll'):
                if any(lower == p for p in skip_patterns):
                    continue
                found.append(os.path.join(dirpath, name))
    # Sort so output is deterministic and the main exe is signed last
    # (it tends to be the most user-visible, so easier to spot in logs).
    found.sort(key=lambda p: (not p.lower().endswith('.dll'), p.lower()))
    return found


def sign_all_binaries(build_output: str, config: SigningConfig) -> int:
    """Sign every .exe and .dll under build_output. Aborts on first failure.

    Returns the number of binaries signed. Skips silently on non-Windows.
    """
    if sys.platform != 'win32':
        print("Skipping signing: not running on Windows.")
        return 0

    resolved = config.resolved()
    resolved.validate()

    binaries = find_binaries(build_output, resolved.skip_patterns)
    if not binaries:
        print("No .exe or .dll files found to sign.")
        return 0

    print()
    print("=" * 60)
    print(f"Signing {len(binaries)} binaries")
    print("=" * 60)
    print(f"  signtool : {resolved.signtool_path}")
    print(f"  aws cli  : {resolved.aws_cli_path}")
    print(f"  cert     : {resolved.cert_path}")
    print(f"  kms key  : {resolved.kms_key_id}")
    print(f"  region   : {resolved.aws_region}")
    print(f"  tsa url  : {resolved.timestamp_url}")
    print()

    width = len(str(len(binaries)))
    for i, binary in enumerate(binaries, start=1):
        rel = os.path.relpath(binary, build_output)
        print(f"  [{i:>{width}}/{len(binaries)}] {rel}")
        sign_file(binary, resolved)

    print()
    print(f"Signed {len(binaries)} binaries successfully.")
    return len(binaries)


# ---------------------------------------------------------------------------
# Single-file package signing
# ---------------------------------------------------------------------------

def verify_file(file_path: str, config: SigningConfig) -> None:
    """Verify file_path's Authenticode signature with the default policy (/pa),
    which also validates the certificate chain and timestamp.
    Raises RuntimeError on failure."""
    signtool = config.resolved().signtool_path
    try:
        _run([signtool, 'verify', '/pa', file_path])
    except subprocess.CalledProcessError as e:
        raise _command_error(f"Verification failed for {file_path}", e) from e


def sign_package(package_path: str, config: SigningConfig) -> None:
    """Sign a single release file (e.g. a self-extracting .exe) and verify it.

    Skips on non-Windows.
    """
    if sys.platform != 'win32':
        print("Skipping package signing: not running on Windows.")
        return

    resolved = config.resolved()
    resolved.validate()

    print()
    print("=" * 60)
    print(f"Signing package {os.path.basename(package_path)}")
    print("=" * 60)

    sign_file(package_path, resolved)
    verify_file(package_path, resolved)

    print(f"Package signed and verified: {os.path.basename(package_path)}")
