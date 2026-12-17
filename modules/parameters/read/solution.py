'''
read the parameters generated from the solution, for example, of a variational problem
'''

from input_output import utils as io
import runtime_arguments as rarg

parameters_file_path = 'parameters_bc_' + rarg.args.problem + '.csv'
parameters = io.read_parameters_from_csv_file(parameters_file_path)