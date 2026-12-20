import colorama as col

import runtime_arguments as rarg

if rarg.args.problem == 'disk':
    rmsh = 'mesh.read.2d.disk.read'
    vp = 'variational_problem'
    prout_bc = 'print_out_bc'


print(f'{col.Fore.CYAN}Loaded {rarg.args.problem} problem{col.Style.RESET_ALL}')
