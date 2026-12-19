import colorama as col

import runtime_arguments as rarg


if rarg.args.problem == 'box_surface':

    fi = 'files_box_surface'
    fsp = 'function_spaces_box_surface'
    rmsh = 'mesh.read.3d.box.surface.box_surface'
    vp = 'variational_problem_bc_box_surface'
    prout_bc = 'print_out_bc_box_surface'
    prout_ic = 'print_out_ic_box_surface'
    prout_da = 'print_out_data_box_surface'
    prout_sol = 'print_out_solution_box_surface'



print(f'{col.Fore.CYAN}Loaded {rarg.args.problem} problem{col.Style.RESET_ALL}')
