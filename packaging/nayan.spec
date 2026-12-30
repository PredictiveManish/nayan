# PyInstaller spec: one file, no Python required on the machine that runs it.
#
#   pyinstaller packaging/nayan.spec
#
# The web assets are bundled as data, so the dashboard works from the frozen app
# exactly as it does from a checkout.

import os

from PyInstaller.utils.hooks import collect_submodules

# paths are resolved from this spec file, not from the shell's cwd
HERE = os.path.dirname(os.path.abspath(SPEC))
ROOT = os.path.dirname(HERE)

# uvicorn loads its loop and protocol implementations by name at runtime, so
# they have to be collected explicitly. Everything else is found normally.
hiddenimports = collect_submodules("uvicorn") + [
    "nayan.server",
    "nayan.cli",
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
]

datas = [(os.path.join(ROOT, "nayan", "web"), "nayan/web")]

a = Analysis(
    [os.path.join(HERE, "nayan_entry.py")],
    pathex=[ROOT],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        "torch",
        "transformers",
        "safetensors",
        "tensorflow",
        "tensorboard",
        "keras",
        "jax",
        "numpy",
        "h5py",
        "cv2",
        "tkinter",
        "matplotlib",
        "IPython",
        "pandas",
        "scipy",
        "PIL",
        "pytest",
        "notebook",
        "jupyterlab",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="nayan",
    debug=False,
    strip=False,
    upx=False,
    runtime_tmpdir=None,
    console=True,
    icon=None,
)
