import colorama as col

import runtime_arguments as rarg

if rarg.args.problem == 'square_shape_line_a':
    rmsh = 'mesh.read.2d.square.shape_line.square_shape_line'
    vp_I = 'variational_problem_I_bc_square_shape_line_a'
    vp_D = 'variational_problem_D_bc_square_shape_line_a'
    vp_fluid_di = 'variational_problem_fluid_shape_bc_square_shape_line_a'
    vp_fluid_sq = 'variational_problem_fluid_square_bc_square_shape_line_a'
    vp_M = 'variational_problem_M_bc_square_shape_line_a'
    prout_bc = 'print_out_bc_square_shape_line_a'
    prout_sol = 'print_out_solution_bc_square_shape_line_a'

print(f'{col.Fore.CYAN}Loaded {rarg.args.problem} problem{col.Style.RESET_ALL}')
