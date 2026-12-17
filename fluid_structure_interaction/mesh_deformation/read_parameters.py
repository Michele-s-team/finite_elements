from input_output import utils as io

# CHANGE PARAMETERS HERE
exponent = io.read_parameter_from_csv_file("parameters.csv", "exponent", float)
psi = io.read_parameter_from_csv_file("parameters.csv", "psi", float)
psi_dot = io.read_parameter_from_csv_file("parameters.csv", "psi_dot", float)
