import colorama as col

import runtime_arguments as rarg

if rarg.args.problem == 'square_shape_line_a':
    rmsh = 'mesh.read.2d.square.shape_line.square_shape_line'
    vp_I = 'variational_problem_bc_square_shape_line_a'

print(f'{col.Fore.CYAN}Loaded {rarg.args.problem} problem{col.Style.RESET_ALL}')
