from input_output import utils as io
import os
import runtime_arguments as rarg

xdmf_file_path = rarg.args.output_directory
h5_file_path = os.path.join(rarg.args.output_directory, 'h5')
csv_files_path = rarg.args.output_directory
nodal_values_path = os.path.join(csv_files_path, 'nodal_values')

snapshots_path = os.path.join(rarg.args.output_directory, 'snapshots')
snapshots_h5_path = os.path.join(snapshots_path, 'h5')
snapshots_csv_path = os.path.join(snapshots_path, 'csv')
snapshots_mesh_path = os.path.join(snapshots_path, 'mesh')
snapshots_csv_nodal_values_path = os.path.join(snapshots_csv_path, 'nodal_values')