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
