import colorama as col

import runtime_arguments as rarg

if rarg.args.problem == 'line':
    rmsh = 'mesh.read.1d.line.read'
    vp = 'variational_problem_bc_line'
    prout_bc =  'print_out_bc_line'

elif rarg.args.problem == 'square_no_circle':
    rmsh = 'mesh.read.2d.square_no_circle.square_no_circle'
    vp = 'variational_problem_bc_square_no_circle'
    prout_bc =  'print_out_bc_square_no_circle'


print(f'{col.Fore.CYAN}Loaded {rarg.args.problem} problem{col.Style.RESET_ALL}')
