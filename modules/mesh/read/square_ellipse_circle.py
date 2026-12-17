from fenics import *
import importlib
import os

from input_output import utils as io
import mesh.load as lmsh
import mesh.utils as msh
import runtime_arguments as rarg


# radius of the smallest cell in the mesh
r_mesh = lmsh.mesh.hmin()



# 1 read quantities for the whole mesh

# 1.1 read the triangles
sf = msh.read_mesh_components(lmsh.mesh, lmsh.mesh.topology().dim(), os.path.join(rarg.args.input_directory, 'triangle_mesh.xdmf'))

# 1.2 read the lines
mf = msh.read_mesh_components(lmsh.mesh, lmsh.mesh.topology().dim() - 1, os.path.join(rarg.args.input_directory, 'line_mesh.xdmf'))

# 1.3 read the inner (I) lines
mf_I = msh.read_mesh_internal_components(lmsh.mesh, sf, lmsh.parameters[f'sub_mesh_{0}_id'], lmsh.parameters[f'sub_mesh_{1}_id'], lmsh.parameters['ellipse_loop_id'])


# 2. measures for the whole mesh

# 2.1 surface measures
dx = Measure("dx", domain=lmsh.mesh)


# 2.2 line measures

# 2.2.1 external
ds_circle = Measure("ds", domain=lmsh.mesh, subdomain_data=mf, subdomain_id=lmsh.parameters[f"circle_loop_id"])

ds_l = Measure("ds", domain=lmsh.mesh, subdomain_data=mf, subdomain_id=lmsh.parameters[f"line_sub_mesh_{1}_l_id"])
ds_r = Measure("ds", domain=lmsh.mesh, subdomain_data=mf, subdomain_id=lmsh.parameters[f"line_sub_mesh_{1}_r_id"])
ds_t = Measure("ds", domain=lmsh.mesh, subdomain_data=mf, subdomain_id=lmsh.parameters[f"line_sub_mesh_{1}_t_id"])
ds_b = Measure("ds", domain=lmsh.mesh, subdomain_data=mf, subdomain_id=lmsh.parameters[f"line_sub_mesh_{1}_b_id"])

ds_lr = ds_l + ds_r
ds_tb = ds_t + ds_b

ds_lrtb = ds_lr + ds_tb

# 2.2.2 internal
dS_ellipse = Measure("dS", domain=lmsh.mesh, subdomain_data=mf_I, subdomain_id=lmsh.parameters[f"ellipse_loop_id"])
dS_I = [
    Measure("dS", domain=lmsh.mesh, subdomain_data=mf_I, subdomain_id=lmsh.parameters[f'sub_mesh_{0}_id']),
    Measure("dS", domain=lmsh.mesh, subdomain_data=mf_I, subdomain_id=lmsh.parameters[f'sub_mesh_{1}_id'])
]




# 3. measures for sub_meshes
dx_sub_mesh = []

# 3.1 surface measures
for p in range(len(lmsh.sub_meshes)):
    dx_sub_mesh.append(Measure("dx", domain=lmsh.sub_meshes[p], subdomain_data=lmsh.sf_sub_meshes[p], subdomain_id=lmsh.parameters[f"sub_mesh_{p}_id"]))

# 3.2 line measures
ds_sub_mesh = [''] * len(lmsh.sub_meshes)

ds_sub_mesh[0] = dict([ \
    ('ds_circle', Measure("ds", domain=lmsh.sub_meshes[0], subdomain_data=lmsh.mf_sub_meshes[0], subdomain_id=lmsh.parameters[f"circle_loop_id"])), \
    ('ds_ellipse', Measure("ds", domain=lmsh.sub_meshes[0], subdomain_data=lmsh.mf_sub_meshes[0], subdomain_id=lmsh.parameters[f"ellipse_loop_id"])), \
    ])

ds_sub_mesh[1] = dict([ \
    ('ds_l', Measure("ds", domain=lmsh.sub_meshes[1], subdomain_data=lmsh.mf_sub_meshes[1], subdomain_id=lmsh.parameters[f"line_sub_mesh_{1}_l_id"])), \
    ('ds_r', Measure("ds", domain=lmsh.sub_meshes[1], subdomain_data=lmsh.mf_sub_meshes[1], subdomain_id=lmsh.parameters[f"line_sub_mesh_{1}_r_id"])), \
    ('ds_t', Measure("ds", domain=lmsh.sub_meshes[1], subdomain_data=lmsh.mf_sub_meshes[1], subdomain_id=lmsh.parameters[f"line_sub_mesh_{1}_t_id"])), \
    ('ds_b', Measure("ds", domain=lmsh.sub_meshes[1], subdomain_data=lmsh.mf_sub_meshes[1], subdomain_id=lmsh.parameters[f"line_sub_mesh_{1}_b_id"])), \
    ('ds_ellipse', Measure("ds", domain=lmsh.sub_meshes[1], subdomain_data=lmsh.mf_sub_meshes[1], subdomain_id=lmsh.parameters[f"ellipse_loop_id"])) \
    ])
ds_sub_mesh[1]['ds_lr'] = ds_sub_mesh[1]['ds_l'] + ds_sub_mesh[1]['ds_r']
ds_sub_mesh[1]['ds_tb'] = ds_sub_mesh[1]['ds_t'] + ds_sub_mesh[1]['ds_b']
ds_sub_mesh[1]['ds_lrtb'] = ds_sub_mesh[1]['ds_lr'] + ds_sub_mesh[1]['ds_tb']
ds_sub_mesh[1]['ds'] = ds_sub_mesh[1]['ds_lrtb'] + ds_sub_mesh[1]['ds_ellipse']


# 4 indicator functions for sub_mesh_0 and sub_mesh_1 surfaces

# 4.1 I_sub_mesh_0 is a DG0 scalar that equals `1` on DOFs belonging to sub_mesh_0, and `0` to DOFs belonging to sub_mesh_1
I_sub_mesh_0 = msh.region_indicator(lmsh.mesh, sf, lmsh.parameters['sub_mesh_0_id'])

# 4.2 I_sub_mesh_1 is a DG0 scalar that equals `1` on DOFs belonging to sub_mesh_0, and `0` to DOFs belonging to sub_mesh_1 
I_sub_mesh_1 = msh.region_indicator(lmsh.mesh, sf, lmsh.parameters['sub_mesh_1_id'])


# 5. check mesh tags
check_mesh_module = importlib.import_module('mesh.check_tags.square_ellipse_circle')

print(f'Module {__file__} called {check_mesh_module.__file__}', flush=True)

#6. Define boundaries: it is important that these boundaries are defined in the right order, because a definition may call a preceeding one

boundary = [''] * len(lmsh.sub_meshes)
boundary[0] = dict([])

boundary[0]['circle'] = f'on_boundary && sqrt(pow(x[0] - {lmsh.parameters["c"][0]}, 2) + pow(x[1] - {lmsh.parameters["c"][1]}, 2)) < {(lmsh.parameters["r"] + lmsh.parameters["b"]) / 2}'

boundary[1] = dict([ \
    ('l', f'near(x[0], {0})'), \
    ('r', f'near(x[0], {lmsh.parameters["L"]})'), \
    ('t', f'near(x[1], {lmsh.parameters["h"]})'), \
    ('b', f'near(x[1], {0})') \
    ])

boundary[1]['lr'] = f"({boundary[1]['l']}) || ({boundary[1]['r']})"
boundary[1]['tb'] = f"({boundary[1]['t']}) || ({boundary[1]['b']})"

boundary[1]['lrtb'] = f"({boundary[1]['lr']}) || ({boundary[1]['tb']})"

boundary[0]['ellipse'] = f'on_boundary && sqrt(pow(x[0] - {lmsh.parameters["c"][0]}, 2) + pow(x[1] - {lmsh.parameters["c"][1]}, 2)) > {(lmsh.parameters["r"] + lmsh.parameters["b"]) / 2} && !{boundary[1]["lrtb"]}'
boundary[1]['ellipse'] = boundary[0]['ellipse']

boundary[1]['lrtb_ellipse'] = f"({boundary[1]['lrtb']}) || ({boundary[0]['ellipse']})"
