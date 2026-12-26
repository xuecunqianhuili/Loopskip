"""Only this tiny entry point runs inside the R13A simulator interpreter."""

from pathlib import Path
import sys, os

runtime = Path(os.environ["OUT"]).resolve()
parent = Path(os.environ["D"]).resolve()
if not runtime.is_relative_to(parent) or Path.cwd() != runtime:
    raise RuntimeError("invalid writable roots")


def audit(event, args):
    if event == "open":
        f, mode, flags = args
        if not (flags & (os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC)):
            return
    elif event in ("os.mkdir", "os.remove", "os.rmdir", "os.rename", "os.chmod", "os.truncate"):
        f = args[0]
    else:
        return
    if isinstance(f, (str, bytes)):
        p = Path(os.fsdecode(f)).resolve()
        if not p.is_relative_to(parent) and not p.is_relative_to("/dev"):
            raise PermissionError(f"simulator attempted external write: {p}")


sys.addaudithook(audit)
if os.environ["BENCH"] == "robocasa_gr1":
    import gr1_sim

    gr1_sim.OUT = runtime
    _native_client = gr1_sim._client

    def prepare_mjcf():
        # Run after the pinned EGL/robosuite imports and before gym makes any scene.
        client = _native_client()
        from functools import wraps
        from tempfile import TemporaryDirectory
        from robocasa.models.objects.objects import MJCFObject
        from robocasa.models.objects.xml_objects import BlenderObject
        from robosuite.models.base import MujocoXML

        # The two object constructors generate a temporary sibling of their input XML.
        # Give them a private sibling directory. Keep the original base for MuJoCo
        # mesh/texture resolution, including paths with '..' and absolute filenames.
        bases = {}
        resolve = MujocoXML.resolve_asset_dependency

        @wraps(resolve)
        def resolve_assets(obj):
            obj.folder = bases.get(obj.folder, obj.folder)
            return resolve(obj)

        def isolated(init):
            @wraps(init)
            def build(obj, name, mjcf_path, *args, **kwargs):
                source = Path(mjcf_path).absolute()
                with TemporaryDirectory(dir=runtime / "tmp", prefix="mjcf-") as directory:
                    local = Path(directory) / source.name
                    local.symlink_to(source)
                    bases[directory] = str(source.parent)
                    try:
                        return init(obj, name, str(local), *args, **kwargs)
                    finally:
                        bases.pop(directory)
            return build

        MujocoXML.resolve_asset_dependency = resolve_assets
        for cls in (MJCFObject, BlenderObject):
            cls.__init__ = isolated(cls.__init__)
        gr1_sim._client = _native_client
        return client

    gr1_sim._client = prepare_mjcf
sys.path.insert(0, str(Path(os.environ["A"]) / "src"))
import bridge

if Path(bridge.__file__).resolve() != Path(os.environ["A"]) / "src/bridge.py":
    raise RuntimeError("wrong simulator bridge")
if __name__ == "__main__":
    bridge.main()
