import colorama as col

import runtime_arguments as rarg

if rarg.args.problem == 'line':
    rmsh = 'mesh.read.1d.line.line'
    vp = 'variational_problem_bc_line'
    prout_bc = 'print_out_bc_line'
    
elif rarg.args.problem == 'line_vertex':
    rmsh = 'mesh.read.1d.line.vertex.line_vertex'
    vp = 'variational_problem_bc_line_vertex'
    prout_bc = 'print_out_bc_line_vertex'

elif rarg.args.problem == 'disk':
    rmsh = 'mesh.read.2d.disk.disk'
    vp = 'variational_problem_bc_disk'
    prout_bc = 'print_out_bc_disk'

elif rarg.args.problem == 'disk_vertices':
    rmsh = 'mesh.read.2d.disk.vertices.disk_vertices'
    vp = 'variational_problem_bc_disk_vertices'
    prout_bc = 'print_out_bc_disk_vertices'

elif rarg.args.problem == 'disk_vertices_tangent':
    rmsh = 'mesh.read.2d.disk.vertices.disk_vertices'
    vp = 'variational_problem_bc_disk_vertices_tangent'
    prout_bc = 'print_out_bc_disk_vertices_tangent'

elif rarg.args.problem == 'ring_slice':
    rmsh = 'mesh.read.2d.ring.slice.ring_slice'
    vp = 'variational_problem_bc_ring_slice'
    prout_bc = 'print_out_bc_ring_slice'

elif rarg.args.problem == 'half_circle_line':

    rmsh = 'mesh.read.2d.half_circle_line.half_circle_line'
    vp = 'variational_problem_bc_half_circle_line'
    prout_bc = 'print_out_bc_half_circle_line'

elif rarg.args.problem == 'ring':

    rmsh = 'mesh.read.2d.ring.ring'
    vp = 'variational_problem_bc_ring'
    prout_bc = 'print_out_bc_ring'

elif rarg.args.problem == 'ring_symmetric':

    rmsh = 'mesh.read.2d.ring.ring'
    vp = 'variational_problem_bc_ring'
    prout_bc = 'print_out_bc_ring'

elif rarg.args.problem == 'ring_circle':

    rmsh = 'mesh.read.2d.ring.circle.ring_circle'
    vp = 'variational_problem_bc_ring_circle'
    prout_bc = 'print_out_bc_ring_circle'

elif rarg.args.problem == 'square_no_circle':
    rmsh = 'mesh.read.2d.square_no_circle.square_no_circle'
    vp = 'variational_problem_bc_square_no_circle'
    prout_bc = 'print_out_bc_square_no_circle'
    
elif rarg.args.problem == 'square_no_circle_mirror':
    rmsh = 'mesh.read.2d.square_no_circle.square_no_circle'
    vp = 'variational_problem_bc_square_no_circle_mirror'
    prout_bc = 'print_out_bc_square_no_circle_mirror'

elif rarg.args.problem == 'two_squares_no_circle':
    rmsh = 'mesh.read.2d.square_no_circle.two_squares_no_circle.two_squares_no_circle'
    vp = 'variational_problem_bc_two_squares_no_circle'
    prout_bc = 'print_out_bc_two_squares_no_circle'

elif rarg.args.problem == 'square':
    rmsh = 'mesh.read.2d.square.square'
    vp = 'variational_problem_bc_square'
    prout_bc = 'print_out_bc_square'

elif rarg.args.problem == 'square_symmetric_top_bottom':
    rmsh = 'mesh.read.2d.square.square'
    vp = 'variational_problem_bc_square_symmetric_top_bottom'
    prout_bc = 'print_out_bc_square_symmetric_top_bottom'

elif rarg.args.problem == 'square_symmetric_left_right_top_bottom':
    rmsh = 'mesh.read.2d.square.square'
    vp = 'variational_problem_bc_square_symmetric_left_right_top_bottom'
    prout_bc = 'print_out_bc_square_symmetric_left_right_top_bottom'
    
elif rarg.args.problem == 'square_half_circle':
    rmsh = 'mesh.read.2d.square.half_circle.square_half_circle'
    vp = 'variational_problem_bc_square_half_circle'
    prout_bc = 'print_out_bc_square_half_circle'

elif rarg.args.problem == 'square_ellipse':
    rmsh = 'mesh.read.2d.square.ellipse.square_ellipse'
    vp = 'variational_problem_bc_square_ellipse'
    prout_bc = 'print_out_bc_square_ellipse'

elif rarg.args.problem == 'square_ellipse_circle':
    rmsh = 'mesh.read.2d.square.ellipse.circle.square_ellipse_circle'
    vp = 'variational_problem_bc_square_ellipse_circle'
    prout_bc = 'print_out_bc_square_ellipse_circle'

elif rarg.args.problem == 'square_polygon':
    rmsh = 'mesh.read.2d.square.polygon.square_polygon'
    vp = 'variational_problem_bc_square_polygon'
    prout_bc = 'print_out_bc_square_polygon'

elif rarg.args.problem == 'ball':
    rmsh = 'mesh.read.3d.ball'
    vp = 'variational_problem_bc_ball'
    prout_bc = 'print_out_bc_ball'

elif rarg.args.problem == 'box':
    rmsh = 'mesh.read.3d.box.box'
    vp = 'variational_problem_bc_box'
    prout_bc = 'print_out_bc_box'

elif rarg.args.problem == 'box_ball':
    rmsh = 'mesh.read.3d.box.ball.box_ball'
    vp = 'variational_problem_bc_box_ball'
    prout_bc = 'print_out_bc_box_ball'
    
elif rarg.args.problem == 'box_surface':
    rmsh = 'mesh.read.3d.box.surface.box_surface'
    vp = 'variational_problem_bc_box_surface'
    prout_bc = 'print_out_bc_box_surface'


print(f'{col.Fore.CYAN}Loaded {rarg.args.problem} problem{col.Style.RESET_ALL}')
