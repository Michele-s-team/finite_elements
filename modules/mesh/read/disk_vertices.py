from fenics import *

import importlib
from input_output import utils as io
import mesh.load as lmsh
import mesh.utils as msh
import runtime_arguments as rarg

# read the triangles
sf = msh.read_mesh_components(lmsh.mesh, 2, rarg.args.input_directory + "/triangle_mesh.xdmf")
# read the lines
mf = msh.read_mesh_components(lmsh.mesh, 1, rarg.args.input_directory + "/line_mesh.xdmf")
# read the vertices
vf = msh.read_mesh_components(lmsh.mesh, 0, rarg.args.input_directory + "/vertex_mesh.xdmf")

# radius of the smallest cell in the mesh
r_mesh = lmsh.mesh.hmin()





# define measures
# define surface measure
dx = Measure("dx", domain=lmsh.mesh, subdomain_data=sf, subdomain_id=lmsh.parameters['surface_id'])
# define line measure
ds = Measure("ds", domain=lmsh.mesh, subdomain_data=mf, subdomain_id=lmsh.parameters['circle_id'])
# define internal facet measure
dS = Measure("dS", domain=lmsh.mesh)

# define vertex measure
dP = []
for i in range(lmsh.parameters['N']):
    dP.append(Measure("dP", domain=lmsh.mesh, subdomain_data=vf, subdomain_id=lmsh.parameters['vertex_0_id'] + i))


check_mesh_module = importlib.import_module('mesh.check_tags.disk_vertices')

print(f'Module {__file__} called {check_mesh_module.__file__}', flush=True)
