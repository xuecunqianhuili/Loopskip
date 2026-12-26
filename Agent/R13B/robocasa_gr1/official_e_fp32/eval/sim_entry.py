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


def ordered_boxes(ctx):
    """Submit the original box triangles in two batches, without shared interior edges on each face per batch.

    MuJoCo 3.2.6 render_context.c makeBuiltin(), mjrBOX (render_context.h).
    Preserve each face's winding, normals, grid, 0--2 diagonal and sample positions.
    Keep the native 4x EGL multisample framebuffer, textures, shading and resolve.
    """
    import mujoco
    from OpenGL import GL
    con = ctx.con
    n = int(ctx.model._model.vis.quality.numquads)
    if (mujoco.__version__, n, con.rangeBuiltin, con.offSamples) != ("3.2.6", 4, 8, 4):
        raise RuntimeError("unexpected MuJoCo box geometry or sampling")
    slot = con.baseBuiltin + 6
    if not GL.glIsList(slot):
        raise RuntimeError("missing MuJoCo box display list")
    grid = [2 * i / n - 1 for i in range(n + 1)]
    GL.glNewList(slot, GL.GL_COMPILE)
    for indices in ((0, 1, 2), (0, 2, 3)):
        GL.glBegin(GL.GL_TRIANGLES)
        for x in range(n):
            for y in range(n):
                for axis, direction in ((2,1), (2,-1), (0,1), (0,-1), (1,-1), (1,1)):
                    normal = [0, 0, 0]
                    normal[axis] = direction
                    GL.glNormal3f(*normal)
                    u, v = [i for i in range(3) if i != axis]
                    reverse = (axis == 1) != (direction < 0)
                    for index in indices:
                        point = normal.copy()
                        point[u] = grid[x + int(index in (1, 2))]
                        point[v] = grid[y + int((index >= 2) != reverse)]
                        GL.glVertex3f(*point)
        GL.glEnd()
    GL.glEndList()
    if GL.glGetError() != GL.GL_NO_ERROR:
        raise RuntimeError("box submission failed")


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

        # EGL 4x MSAA may produce two raw RGB byte streams across a textured
        # box's diagonal. Submit the same 0-2 triangles in two edge-disjoint
        # groups per face. No image postprocessing or second render.
        from robosuite.utils.binding_utils import MjRenderContext
        native_buffers = MjRenderContext._set_mujoco_context_and_buffers

        @wraps(native_buffers)
        def prepare_buffers(ctx):
            native_buffers(ctx)
            ordered_boxes(ctx)
            import runpy
            runpy.run_path(str(parent / "eval/precision.py"))["install"](ctx)

        MjRenderContext._set_mujoco_context_and_buffers = prepare_buffers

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
