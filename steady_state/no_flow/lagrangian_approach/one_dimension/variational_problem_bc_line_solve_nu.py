from fenics import *
import importlib
import ufl as ufl

from command import utils as cmd
import differential_geometry.boundary.geometry as bgeo
import differential_geometry.manifold.geometry as geo
from calculus import function as fu
from input_output import utils as io
import parameters.read.solution as rpam
import switch_problem as swi

fsp = importlib.import_module(swi.fsp)
rmsh = importlib.import_module(swi.rmsh)

cmd.set_gauge('arc_length')

i, j, k, l, alpha = ufl.indices(5)


class sigma_Expression(UserExpression):
    def eval(self, values, x):
        values[0] = rpam.parameters["sigma_const"]

    def value_shape(self):
        return (1,)


# reference configuration of the manifold, a straight line which coincides with the mesh line
class X_ref_Expression(UserExpression):
    def eval(self, values, x):
        values[0] = x[0]
        values[1] = 0

    def value_shape(self):
        return (2,)

fsp.sigma.interpolate(sigma_Expression(element=fsp.Q_sigma.ufl_element()))
fsp.X_ref.interpolate(X_ref_Expression(element=fsp.Q_X.ufl_element()))

# uncomment this to set the initial profiles from the ODE soltion
#
print("Reading the initial profiles from file ...")
fu.read_from_file(io.add_trailing_slash(rpam.parameters['solution_ode_path']) + 'psi.csv', fsp.psi_0)
fu.read_from_file(io.add_trailing_slash(rpam.parameters['solution_ode_path']) + 'mu.csv', fsp.mu_0)
fu.read_from_file(io.add_trailing_slash(rpam.parameters['solution_ode_path']) + 'u.csv', fsp.u_0)
fu.read_from_file(io.add_trailing_slash(rpam.parameters['solution_ode_path']) + 'nu.csv', fsp.nu_0)

fsp.assigner.assign(fsp.phi, [fsp.psi_0, fsp.mu_0, fsp.u_0, fsp.nu_0])
print('... done')
# 

# boundary conditions (BCs)

bc_psi_l = DirichletBC(fsp.Q.sub(0), Constant(rpam.parameters["psi_l"]), rmsh.boundary_l)
bc_psi_r = DirichletBC(fsp.Q.sub(0), Constant(rpam.parameters["psi_r"]), rmsh.boundary_r)

bc_u_l = DirichletBC(fsp.Q.sub(2), Constant((rpam.parameters["u_l"][0], rpam.parameters["u_l"][1])), rmsh.boundary_l)
bc_u1_r = DirichletBC(fsp.Q.sub(2).sub(0), Constant(rpam.parameters["u_r"][0]), rmsh.boundary_r)


bcs = [bc_psi_l, bc_psi_r, bc_u_l, bc_u1_r]

# Define variational problem

F_psi = ( \
                    rpam.parameters["kappa"] * ( \
                        geo.g_c(fsp.psi, fsp.nu)[i, j] * (fsp.mu.dx(j)) * (fsp.nu_psi.dx(i)) \
                        - 2.0 * fsp.mu * ((fsp.mu ** 2) - geo.K(fsp.psi, fsp.nu)) * fsp.nu_psi) + fsp.sigma * fsp.mu * fsp.nu_psi \
            ) * geo.sqrt_detg(fsp.psi, fsp.nu) * rmsh.dx \
        - ( \
                    (rpam.parameters["kappa"] * (bgeo.n_lr(fsp.psi, fsp.nu))[i] * fsp.nu_psi * (fsp.mu.dx(i))) * bgeo.sqrt_deth_lr(fsp.psi) * rmsh.ds
        )

F_mu = ((fsp.mu - geo.H(fsp.psi, fsp.nu)) * fsp.nu_mu) * geo.sqrt_detg(fsp.psi, fsp.nu) * rmsh.dx

F_X = ((fsp.X_ref[alpha] + fsp.u[alpha]).dx(0) - geo.e(fsp.psi, fsp.nu)[0, alpha]) * fsp.nu_u[alpha] * geo.sqrt_detg(fsp.psi, fsp.nu) * rmsh.dx

# this term penalizes spatial variations of nu, enforcing nu = const
F_nu = rpam.parameters["alpha"] / rmsh.r_mesh * (fsp.nu.dx(i) * fsp.nu_nu.dx(i)) * rmsh.dx

F_N = rpam.parameters["alpha"] / rmsh.r_mesh * ( \
    # these terms constrain mu = H(psi) on the boundary
        ((fsp.mu - geo.H(fsp.psi, fsp.nu)) * fsp.nu_mu) * bgeo.sqrt_deth_lr(fsp.psi) * rmsh.ds \
        + ((fsp.X_ref[alpha] + fsp.u[alpha]).dx(0) - geo.e(fsp.psi, fsp.nu)[0, alpha]) * fsp.nu_u[alpha] * bgeo.sqrt_deth_lr(fsp.psi) * rmsh.ds \
        # this term constraints u1 = u1_r on te r boundary
        + (fsp.u[1] - rpam.parameters['u_r'][1]) * fsp.nu_u[1] * bgeo.sqrt_deth_lr(fsp.psi) * rmsh.ds_r
)

# total functional for the mixed problem
F = (F_psi + F_mu + F_X + F_nu) + F_N
