import colorama as col

import runtime_arguments as rarg

if rarg.args.problem == 'square_a':
    rmsh = 'mesh.read.2d.square.square'
    vp = 'variational_problem_bc_square_a'
    prout_bc = 'print_out_bc_square_a'


print(f'{col.Fore.CYAN}Loaded {rarg.args.problem} problem{col.Style.RESET_ALL}')
