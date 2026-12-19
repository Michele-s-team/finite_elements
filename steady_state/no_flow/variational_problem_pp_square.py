import importlib
import ufl as ufl

from command import utils as cmd
import function_spaces as fsp
import physics.utils as phys
import differential_geometry.manifold.geometry as geo
rmsh = importlib.import_module('mesh.read.2d.square.square')
import parameters.read.solution as rpam
import switch_problem as swi

vp = importlib.import_module(swi.vp)

cmd.set_gauge('monge')

i, j, k, l = ufl.indices( 4 )

bc_pp_tau = []

F_pp_tau = phys.lhs_force_balance_equation(rpam.parameters["kappa"], fsp.omega, fsp.mu, fsp.sigma, fsp.tau) * fsp.nu_tau * geo.sqrt_detg(fsp.omega) * rmsh.dx
