import sys

module_path = '/home/fenics/shared/modules'
sys.path.append(module_path)

import runtime_arguments as rarg
from input_output import utils as io

xdmf_file_path = io.add_trailing_slash(rarg.args.output_directory)
h5_file_path = io.add_trailing_slash(rarg.args.output_directory) + 'h5/'
csv_files_path = io.add_trailing_slash(rarg.args.output_directory)
nodal_values_path = io.add_trailing_slash(csv_files_path + 'nodal_values/')

snapshots_path = io.add_trailing_slash(rarg.args.output_directory) + 'snapshots/'
snapshots_h5_path = io.add_trailing_slash(snapshots_path + 'h5/')
snapshots_csv_path = io.add_trailing_slash(snapshots_path + 'csv/')
snapshots_csv_nodal_values_path = io.add_trailing_slash(snapshots_csv_path + 'nodal_values/')