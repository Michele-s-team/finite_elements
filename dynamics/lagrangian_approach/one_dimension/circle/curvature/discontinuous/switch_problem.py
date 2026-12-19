import colorama as col

import runtime_arguments as rarg


if rarg.args.problem == 'square_shape_line_a':

    fsp = 'function_spaces_square_shape_line'
    rmsh = 'mesh.read.2d.square.shape_line.square_shape_line'
    vp = 'variational_problem_bc_square_shape_line'
    prout_sol = 'print_out_solution_square_shape_line'
    sh = 'shape_square_shape_line_a'

elif rarg.args.problem == 'square_shape_line_b':

    fsp = 'function_spaces_square_shape_line'
    rmsh = 'mesh.read.2d.square.shape_line.square_shape_line'
    vp = 'variational_problem_bc_square_shape_line'
    prout_sol = 'print_out_solution_square_shape_line'
    sh = 'shape_square_shape_line_b'


print(f'{col.Fore.CYAN}Loaded {rarg.args.problem} problem{col.Style.RESET_ALL}')
