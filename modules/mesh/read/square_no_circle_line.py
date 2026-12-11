from fenics import *
import importlib

import input_output as io
import mesh.load as lmsh
import mesh.utils as msh
import runtime_arguments as rarg


parameters = io.read_parameters_from_csv_file(
    rarg.args.input_directory + "/mesh_metadata.csv"
)

# Read the triangles.
sf = msh.read_mesh_components(lmsh.mesh,lmsh.mesh.topology().dim(),rarg.args.input_directory + "/triangle_mesh.xdmf")

# read the boundary lines.
mf = msh.read_mesh_components(lmsh.mesh, lmsh.mesh.topology().dim() - 1,rarg.args.input_directory + "/line_mesh.xdmf")

#smallest cell size in each submesh.
r_mesh = [mesh.hmin()for mesh in lmsh.sub_meshes]

print(f"r_mesh = {r_mesh}")

# create line and surface elements for sub_meshes
dx_sub_mesh = []

for p in range(len(lmsh.sub_meshes)):
    dx_sub_mesh.append(  Measure("dx",domain=lmsh.sub_meshes[p],
            subdomain_data=lmsh.sf_sub_meshes[p],subdomain_id=parameters[f"sub_mesh_{p}_id"]))

ds_sub_mesh = [None] * len(lmsh.sub_meshes)

ds_sub_mesh[0] = {
    "ds_l": Measure("ds",domain=lmsh.sub_meshes[0],subdomain_data=lmsh.mf_sub_meshes[0],subdomain_id=parameters["line_sub_mesh_0_l_id"] ),
    "ds_r": Measure( "ds",domain=lmsh.sub_meshes[0],subdomain_data=lmsh.mf_sub_meshes[0],subdomain_id=parameters["line_sub_mesh_0_r_id"]),
    "ds_t": Measure("ds", domain=lmsh.sub_meshes[0],subdomain_data=lmsh.mf_sub_meshes[0],subdomain_id=parameters["sub_mesh_1_id"]),
    "ds_b": Measure("ds", domain=lmsh.sub_meshes[0],subdomain_data=lmsh.mf_sub_meshes[0],subdomain_id=parameters["line_sub_mesh_0_b_id"])
}

ds_sub_mesh[0]["ds_lr"] = (  ds_sub_mesh[0]["ds_l"] + ds_sub_mesh[0]["ds_r"])

ds_sub_mesh[0]["ds_tb"] = (ds_sub_mesh[0]["ds_t"] + ds_sub_mesh[0]["ds_b"])

ds_sub_mesh[0]["ds"] = ( ds_sub_mesh[0]["ds_lr"] + ds_sub_mesh[0]["ds_tb"])

ds_sub_mesh[1] = {
    "ds_l": Measure("ds",domain=lmsh.sub_meshes[1],subdomain_data=lmsh.mf_sub_meshes[1],subdomain_id=parameters["vertex_sub_mesh_1_l_id"]),
    "ds_r": Measure("ds",domain=lmsh.sub_meshes[1],subdomain_data=lmsh.mf_sub_meshes[1],subdomain_id=parameters["vertex_sub_mesh_1_r_id"]),
    "ds": Measure("ds", domain=lmsh.sub_meshes[1],  subdomain_data=lmsh.mf_sub_meshes[1])
}


import importlib
check_mesh_module = importlib.import_module('mesh.check_tags.square_no_circle_line')

print(f'Module {__file__} called {check_mesh_module.__file__}', flush=True)

# Define boundaries: it is important that these boundaries are defined in the right order, because a definition may call a preceeding one
boundary = [None] * len(lmsh.sub_meshes)

# sub_mesh 0
boundary[0] = {
    "l": "near(x[0], 0)",
    "r": f'near(x[0], {parameters["L"]})',
    "t": (f'near(x[1], {parameters["h"]} + 'f'{parameters["A"]}*cos({parameters["n"]}*pi*x[0]))'),
    "b": (f'near(x[1], 'f'{parameters["A"]}*cos({parameters["n"]}*pi*x[0]))')
}

boundary[0]["lr"] = f"({boundary[0]['l']}) || ({boundary[0]['r']})"
boundary[0]["tb"] = f"({boundary[0]['t']}) || ({boundary[0]['b']})"
boundary[0]["lrtb"] = f"({boundary[0]['lr']}) || ({boundary[0]['tb']})"

# sub_mesh 1
boundary[1] = dict([ \
    ('l', f'near(x[0], {0})'), \
    ('r', f'near(x[0], {parameters["L"]})') \
    ])
boundary[1]["lr"] = (f"({boundary[1]['l']}) || ({boundary[1]['r']})")

