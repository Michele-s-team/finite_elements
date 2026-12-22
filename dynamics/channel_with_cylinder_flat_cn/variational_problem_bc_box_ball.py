from fenics import *
import importlib
import ufl as ufl

import function_spaces as fsp
import parameters.read.solution as rpam
import switch_problem as swi

rmsh = importlib.import_module(swi.rmsh)

i, j, k, l = ufl.indices(4)


dt = rpam.parameters['T'] / rpam.parameters['num_steps']  # time step size


# trial analytical expression for a vector
class TangentVelocityExpression(UserExpression):
    def eval(self, values, x):
        values[0] = 0.0
        values[1] = 0.0
        values[2] = 0.0

    def value_shape(self):
        return (3,)


# trial analytical expression for the  surface tension sigma(x,y)
class SurfaceTensionExpression(UserExpression):
    def eval(self, values, x):
        values[0] = 0.0

    def value_shape(self):
        return (1,)



v__profile_le = Expression((f'{rpam.parameters["v__l_const"]} * 4.0*1.5*x[1]*({rmsh.lmsh.parameters["L"][1]} - x[1]) / pow({rmsh.lmsh.parameters["L"][1]}, 2) * 4.0*1.5*x[2]*({rmsh.lmsh.parameters["L"][2]} - x[2]) / pow({rmsh.lmsh.parameters["L"][2]}, 2)', '0', '0'), degree=2)

bc_v__inflow = DirichletBC(fsp.Q_v, v__profile_le, rmsh.boundary_le)
bc_v__tobo = DirichletBC(fsp.Q_v, Constant((0, 0, 0)), rmsh.boundary_tobo)
bc_v__frba = DirichletBC(fsp.Q_v, Constant((0, 0, 0)), rmsh.boundary_frba)
bc_v__sphere = DirichletBC(fsp.Q_v, Constant((0, 0, 0)), rmsh.boundary_sphere)

bc_phi_ri = DirichletBC(fsp.Q, Constant(0), rmsh.boundary_ri)

# boundary conditions for the surface_tension p
bc_v_ = [bc_v__inflow, bc_v__tobo, bc_v__frba, bc_v__sphere]
bc_phi = [bc_phi_ri]

# Define variational problem for step 1
# step 1 for v
F1 = ( \
                 rpam.parameters['rho'] * ((fsp.v_[i] - fsp.v_n_1[i]) / dt \
                        + (3.0 / 2.0 * fsp.v_n_1[j] - 1.0 / 2.0 * fsp.v_n_2[j]) * (fsp.V[i]).dx(j)) * fsp.nu[i] \
                 + fsp.sigma_n_32 * (fsp.nu[i]).dx(i) + rpam.parameters['mu'] * ((fsp.V[i]).dx(j) + (fsp.V[j]).dx(i)) * (fsp.nu[j]).dx(i) \
         ) * rmsh.dx

# step 2
F2 = ((fsp.phi.dx(i)) * (fsp.q.dx(i)) + (rpam.parameters['rho'] / dt) * ((fsp.v_)[i].dx(i)) * fsp.q) * rmsh.dx

# Define variational problem for step 3
F3 = (((fsp.v_n[i] - fsp.v_[i]) + (dt / rpam.parameters['rho']) * (fsp.phi.dx(i))) * fsp.nu[i]) * rmsh.dx
