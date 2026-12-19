import colorama as col

import runtime_arguments as rarg

if rarg.args.problem == 'square':
    rmsh = 'mesh.read.2d.square.square'

elif rarg.args.problem == 'square_ellipse':
    rmsh = 'mesh.read.2d.square.ellipse.square_ellipse'

elif rarg.args.problem == 'square_ellipse_circle':
    rmsh = 'mesh.read.2d.square.ellipse.circle.square_ellipse_circle'

elif rarg.args.problem == 'box_ball':
    rmsh = 'mesh.read.3d.box.ball.box_ball'

print(f'{col.Fore.CYAN}Loaded {rarg.args.problem} problem{col.Style.RESET_ALL}')
