"""LaunchAgent daemon management for audiodb server instances."""

import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PLIST_DIR = Path.home() / 'Library' / 'LaunchAgents'
LOG_DIR = Path.home() / 'Library' / 'Logs'
LABEL_PREFIX = 'com.audiodb'


def label(name: str) -> str:
    return f"{LABEL_PREFIX}.{name}"


def plist_path(name: str) -> Path:
    return PLIST_DIR / f"{label(name)}.plist"


def log_path(name: str) -> Path:
    return LOG_DIR / f"audiodb-{name}.log"


def _find_python() -> str:
    """Find the Python executable in the current venv or PDM env."""
    # Prefer the venv python (works inside pdm run)
    venv = os.environ.get('VIRTUAL_ENV')
    if venv:
        p = Path(venv) / 'bin' / 'python'
        if p.exists():
            return str(p)
    return sys.executable


def _find_working_dir() -> str:
    """Find the project working directory."""
    # Walk up from this file to find pyproject.toml
    d = Path(__file__).resolve().parent.parent
    if (d / 'pyproject.toml').exists():
        return str(d)
    return os.getcwd()


def create_plist(
    name: str,
    port: int = 57140,
    reply_port: int = 57120,
    paths: Optional[List[str]] = None,
    index_dir: str = 'data',
    config: str = 'config.toml',
) -> Path:
    """Generate a LaunchAgent plist for an audiodb server instance."""
    python = _find_python()
    working_dir = _find_working_dir()
    log_file = str(log_path(name))

    args = [
        python, '-m', 'audiodb', 'run-server',
        '--port', str(port),
        '--reply-port', str(reply_port),
        '--index-dir', index_dir,
        '--config', config,
    ]
    if paths:
        for p in paths:
            args.extend(['--path', p])

    plist = {
        'Label': label(name),
        'ProgramArguments': args,
        'WorkingDirectory': working_dir,
        'StandardOutPath': log_file,
        'StandardErrorPath': log_file,
        'RunAtLoad': True,
        'KeepAlive': True,
        'ProcessType': 'Interactive',
    }

    PLIST_DIR.mkdir(parents=True, exist_ok=True)
    dest = plist_path(name)
    with open(dest, 'wb') as f:
        plistlib.dump(plist, f)

    return dest


def start(
    name: str,
    port: int = 57140,
    reply_port: int = 57120,
    paths: Optional[List[str]] = None,
    index_dir: str = 'data',
    config: str = 'config.toml',
) -> Dict[str, Any]:
    """Create plist and load the LaunchAgent."""
    dest = create_plist(
        name, port=port, reply_port=reply_port,
        paths=paths, index_dir=index_dir, config=config,
    )

    # Unload first if already loaded (ignore errors)
    subprocess.run(
        ['launchctl', 'unload', str(dest)],
        capture_output=True,
    )

    result = subprocess.run(
        ['launchctl', 'load', str(dest)],
        capture_output=True, text=True,
    )

    if result.returncode != 0:
        return {
            'status': 'error',
            'message': result.stderr.strip(),
            'plist': str(dest),
        }

    return {
        'status': 'started',
        'name': name,
        'label': label(name),
        'port': port,
        'plist': str(dest),
        'log': str(log_path(name)),
    }


def stop(name: str) -> Dict[str, Any]:
    """Unload the LaunchAgent and remove the plist."""
    dest = plist_path(name)
    if not dest.exists():
        return {'status': 'not_found', 'name': name}

    result = subprocess.run(
        ['launchctl', 'unload', str(dest)],
        capture_output=True, text=True,
    )

    dest.unlink(missing_ok=True)

    return {
        'status': 'stopped',
        'name': name,
        'label': label(name),
    }


def status(name: str) -> Dict[str, Any]:
    """Check if a named instance is running."""
    dest = plist_path(name)
    info = {
        'name': name,
        'label': label(name),
        'plist_exists': dest.exists(),
        'log': str(log_path(name)),
        'pid': None,
        'running': False,
    }

    if not dest.exists():
        return info

    # Read plist to get port info
    try:
        with open(dest, 'rb') as f:
            plist = plistlib.load(f)
        args = plist.get('ProgramArguments', [])
        for i, a in enumerate(args):
            if a == '--port' and i + 1 < len(args):
                info['port'] = int(args[i + 1])
    except Exception:
        pass

    # Check if running via launchctl
    result = subprocess.run(
        ['launchctl', 'list', label(name)],
        capture_output=True, text=True,
    )
    if result.returncode == 0:
        info['running'] = True
        # Parse PID from output (format: "PID\tStatus\tLabel" or JSON)
        for line in result.stdout.strip().split('\n'):
            parts = line.split('\t')
            if len(parts) >= 1 and parts[0].isdigit():
                info['pid'] = int(parts[0])
                break
        # Also try the structured output
        lines = result.stdout.strip().split('\n')
        for line in lines:
            if '"PID"' in line or 'PID' in line:
                # Try to extract PID
                for part in line.split():
                    if part.strip('";,').isdigit():
                        info['pid'] = int(part.strip('";,'))
                        break

    return info


def list_instances() -> List[Dict[str, Any]]:
    """List all audiodb LaunchAgent instances."""
    instances = []
    if not PLIST_DIR.exists():
        return instances

    for f in sorted(PLIST_DIR.iterdir()):
        if f.name.startswith(f"{LABEL_PREFIX}.") and f.suffix == '.plist':
            name = f.stem[len(LABEL_PREFIX) + 1:]
            instances.append(status(name))

    return instances
