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


class nu_Expression(UserExpression):
    def eval(self, values, x):
        # values[0] = rpam.parameters['nu_const']
        values[0] = (4+x[0]**2)/(1+x[0])

    def value_shape(self):
        return (1,)

# reference configuration of the manifold, a straight line which coincides with the mesh line
class X_ref_Expression(UserExpression):
    def eval(self, values, x):
        values[0] = x[0]
        values[1] = 0

    def value_shape(self):
        return (2,)


fsp.nu.interpolate(nu_Expression(element=fsp.Q_nu.ufl_element()))
fsp.X_ref.interpolate(X_ref_Expression(element=fsp.Q_X.ufl_element()))

# uncomment this to set the initial profiles from the ODE soltion
#
print("Reading the initial profiles from file ...")
fu.read_from_file(io.add_trailing_slash(rpam.parameters['solution_ode_path']) + 'v.csv', fsp.v_0)
fu.read_from_file(io.add_trailing_slash(rpam.parameters['solution_ode_path']) + 'w.csv', fsp.w_0)
fu.read_from_file(io.add_trailing_slash(rpam.parameters['solution_ode_path']) + 'sigma.csv', fsp.sigma_0)
fu.read_from_file(io.add_trailing_slash(rpam.parameters['solution_ode_path']) + 'psi.csv', fsp.psi_0)
fu.read_from_file(io.add_trailing_slash(rpam.parameters['solution_ode_path']) + 'mu.csv', fsp.mu_0)
fu.read_from_file(io.add_trailing_slash(rpam.parameters['solution_ode_path']) + 'u.csv', fsp.u_0)

fsp.assigner.assign(fsp.phi, [fsp.v_0, fsp.w_0, fsp.sigma_0, fsp.psi_0, fsp.mu_0, fsp.u_0])
print('... done')
#

# boundary conditions (BCs)
bc_v_l = DirichletBC(fsp.Q.sub(0), Constant((rpam.parameters['v_l'])), rmsh.boundary_l)

bc_w = DirichletBC(fsp.Q.sub(1), Constant(rpam.parameters['w_l']), rmsh.boundary_l)
bc_sigma_r = DirichletBC(fsp.Q.sub(2), Constant(rpam.parameters['sigma_r']), rmsh.boundary_r)

bc_psi_l = DirichletBC(fsp.Q.sub(3), Constant(rpam.parameters["psi_l"]), rmsh.boundary_l)
bc_psi_r = DirichletBC(fsp.Q.sub(3), Constant(rpam.parameters["psi_r"]), rmsh.boundary_r)

bc_mu_l = DirichletBC(fsp.Q.sub(4), Constant(rpam.parameters["mu_l"]), rmsh.boundary_l)

bc_u_l = DirichletBC(fsp.Q.sub(5), Constant((rpam.parameters["u_l"][0], rpam.parameters["u_l"][1])), rmsh.boundary_l)

bcs = [bc_v_l, bc_w, bc_sigma_r, bc_psi_l, bc_psi_r, bc_mu_l, bc_u_l]

# variational problem


F_v = ( \
                  rpam.parameters['rho'] * ( \
                      (fsp.v[j] * geo.Nabla_v(fsp.v, fsp.psi, fsp.nu)[i, j] - 2.0 * fsp.v[j] * fsp.w * geo.g_c(fsp.psi, fsp.nu)[i, k] * geo.b(fsp.psi, fsp.nu)[k, j]) * fsp.nu_v[i] \
                      + 1.0 / 2.0 * (fsp.w ** 2) * geo.g_c(fsp.psi, fsp.nu)[i, j] * geo.Nabla_f(fsp.nu_v, fsp.psi, fsp.nu)[i, j] \
              ) \
                  + (fsp.sigma * geo.g_c(fsp.psi, fsp.nu)[i, j] * geo.Nabla_f(fsp.nu_v, fsp.psi, fsp.nu)[i, j] \
                     + 2.0 * rpam.parameters['eta'] * geo.d_c(fsp.v, fsp.w, fsp.psi, fsp.nu)[j, i] * geo.Nabla_f(fsp.nu_v, fsp.psi, fsp.nu)[j, i])
      ) * geo.sqrt_detg(fsp.psi, fsp.nu) * rmsh.dx \
      - rpam.parameters['rho'] / 2.0 * ( \
                  ((fsp.w ** 2) * (bgeo.n_lr(fsp.psi, fsp.nu))[i] * fsp.nu_v[i]) * bgeo.sqrt_deth_lr(fsp.psi) * rmsh.ds \
          ) \
      - ( \
                  (fsp.sigma * (bgeo.n_lr(fsp.psi, fsp.nu))[i] * fsp.nu_v[i]) * bgeo.sqrt_deth_lr(fsp.psi) * rmsh.ds \
          ) \
      - 2.0 * rpam.parameters['eta'] * ( \
                  (geo.d_c(fsp.v, fsp.w, fsp.psi, fsp.nu)[i, j] * geo.g(fsp.psi, fsp.nu)[i, k] * (bgeo.n_lr(fsp.psi, fsp.nu))[k] * fsp.nu_v[j]) * bgeo.sqrt_deth_lr(fsp.psi) * rmsh.ds_l \
          ) \
      + (fsp.sigma * (bgeo.n_lr(fsp.psi, fsp.nu))[j] * fsp.nu_v[j]) * bgeo.sqrt_deth_lr(fsp.psi) * rmsh.ds_r

F_w = (fsp.w * fsp.nu_w) * geo.sqrt_detg(fsp.psi, fsp.nu) * rmsh.dx

F_sigma = (geo.Nabla_v(fsp.v, fsp.psi, fsp.nu)[i, i] - 2.0 * fsp.mu * fsp.w) * fsp.nu_sigma * geo.sqrt_detg(fsp.psi, fsp.nu) * rmsh.dx

F_psi = ( \
                    rpam.parameters['rho'] * (fsp.v[i] * fsp.v[k] * geo.b(fsp.psi, fsp.nu)[k, i]) * fsp.nu_psi \
                    - rpam.parameters['rho'] * fsp.w * geo.Nabla_v(geo.vector_times_scalar(fsp.v, fsp.nu_psi), fsp.psi, fsp.nu)[i, i] \
                    + 2.0 * rpam.parameters['kappa'] * ( \
                                - geo.g_c(fsp.psi, fsp.nu)[i, j] * (fsp.mu.dx(i)) * (fsp.nu_psi.dx(j)) \
                                + 2.0 * fsp.mu * (fsp.mu ** 2 - geo.K(fsp.psi, fsp.nu)) * fsp.nu_psi \
                        ) \
                    - ( \
                                2.0 * fsp.sigma * fsp.mu \
                                + 2.0 * rpam.parameters['eta'] * (geo.g_c(fsp.psi, fsp.nu)[i, k] * geo.Nabla_v(fsp.v, fsp.psi, fsp.nu)[j, k] *
                                                                  (geo.b(fsp.psi, fsp.nu))[i, j] - 2.0 * fsp.w * (2.0 * fsp.mu ** 2 - geo.K(fsp.psi, fsp.nu)))
                    ) * fsp.nu_psi
        ) * geo.sqrt_detg(fsp.psi, fsp.nu) * rmsh.dx \
        + rpam.parameters['rho'] * ( \
                    (fsp.w * fsp.nu_psi * (bgeo.n_lr(fsp.psi, fsp.nu))[j] * geo.g(fsp.psi, fsp.nu)[j, i] * fsp.v[i]) * bgeo.sqrt_deth_lr(fsp.psi) * rmsh.ds \
            ) \
        + 2.0 * rpam.parameters['kappa'] * ( \
                    ((bgeo.n_lr(fsp.psi, fsp.nu))[i] * (fsp.mu.dx(i)) * fsp.nu_psi) * bgeo.sqrt_deth_lr(fsp.psi) * rmsh.ds \
            )

F_mu = ((fsp.mu - geo.H(fsp.psi, fsp.nu)) * fsp.nu_mu) * geo.sqrt_detg(fsp.psi, fsp.nu) * rmsh.dx

F_X = ((fsp.X_ref[alpha] + fsp.u[alpha]).dx(0) - geo.e(fsp.psi, fsp.nu)[0, alpha]) * fsp.nu_u[alpha] * geo.sqrt_detg(fsp.psi, fsp.nu) * rmsh.dx

F_N = rpam.parameters["alpha"] / rmsh.r_mesh * ( \
    # these terms constrain mu = H(psi) on the boundary
        ((fsp.mu - geo.H(fsp.psi, fsp.nu)) * fsp.nu_mu) * bgeo.sqrt_deth_lr(fsp.psi) * rmsh.ds \
    )

# total functional for the mixed problem
F = (F_v + F_w + F_sigma + F_psi + F_mu + F_X) + F_N
