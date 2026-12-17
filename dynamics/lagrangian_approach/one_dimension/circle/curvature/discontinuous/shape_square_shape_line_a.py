import importlib
import numpy as np

import switch_problem as swi

rmsh = importlib.import_module(swi.rmsh)

'''
the curve y_s in the reference configuration and its derivative 
Input values: 
    - 's' :  the parametric coordinate 0 < s < 1
Return values; 
    - 'y_s', 'd y_s/ds': y(s) and d y(s) / ds
'''

'''
# case rotation_angle = 0
def y_s_dy_ds(s):

    return np.array([rmsh.lmsh.parameters['a'] + rmsh.lmsh.parameters['c'][0] - 2.0 * rmsh.lmsh.parameters['a'] / (2.0 + np.cos(2.0 * np.pi * s)),
                     rmsh.lmsh.parameters['c'][1] + rmsh.lmsh.parameters['b'] * np.sin(2.0 * np.pi * s)]), \
           np.array([-4.0 * rmsh.lmsh.parameters['a'] * np.pi * np.sin(2.0 * np.pi * s) / (2.0 + np.cos(2.0 * np.pi * s))**2,
                      2.0 * rmsh.lmsh.parameters['b'] * np.pi * np.cos(2.0 * np.pi * s)])

'''
'''
# case rotation_angle = pi - pi/4
def y_s_dy_ds(s):

    return np.add(rmsh.lmsh.parameters['c'], [
               - rmsh.lmsh.parameters['a'] * np.cos(2.0 * np.pi * s) / (np.sqrt(2.0) * (2.0 + np.cos(2.0 * np.pi * s))) - rmsh.lmsh.parameters['b'] * np.sin(2.0 * np.pi * s) / np.sqrt(2.0),
               + rmsh.lmsh.parameters['a'] * np.cos(2.0 * np.pi * s) / (np.sqrt(2.0) * (2.0 + np.cos(2.0 * np.pi * s))) - rmsh.lmsh.parameters['b'] * np.sin(2.0 * np.pi * s) / np.sqrt(2.0)
           ]), \
           np.array([
               np.sqrt(2.0) * np.pi * (- rmsh.lmsh.parameters['b'] * np.cos(2.0 * np.pi * s) + 2.0 * rmsh.lmsh.parameters['a'] * np.sin(2.0 * np.pi * s) / (2.0 + np.cos(2.0 * np.pi * s))**2),
               np.sqrt(2.0) * np.pi * (- rmsh.lmsh.parameters['b'] * np.cos(2.0 * np.pi * s) - 2.0 * rmsh.lmsh.parameters['a'] * np.sin(2.0 * np.pi * s) / (2.0 + np.cos(2.0 * np.pi * s))**2)
           ])

'''

# case rotation angle = 2 pi - pi /4
def y_s_dy_ds(s):

    return np.add(rmsh.lmsh.parameters['c'], [
               rmsh.lmsh.parameters['a'] * np.cos(2.0 * np.pi * s) / (np.sqrt(2.0) * (2.0 + np.cos(2.0 * np.pi * s))) + rmsh.lmsh.parameters['b'] * np.sin(2.0 * np.pi * s) / np.sqrt(2.0),
               - rmsh.lmsh.parameters['a'] * np.cos(2.0 * np.pi * s) / (np.sqrt(2.0) * (2.0 + np.cos(2.0 * np.pi * s))) + rmsh.lmsh.parameters['b'] * np.sin(2.0 * np.pi * s) / np.sqrt(2.0)
           ]), \
           np.array([
               np.sqrt(2.0) * rmsh.lmsh.parameters['b'] * np.pi * np.cos(2.0 * np.pi * s) + np.sqrt(2.0) * rmsh.lmsh.parameters['a'] * np.pi * np.cos(2.0 * np.pi * s) * np.sin(2.0 * np.pi * s) / (2.0 + np.cos(2.0 * np.pi * s))**2 - np.sqrt(2.0) * rmsh.lmsh.parameters['a'] * np.pi * np.sin(2.0 * np.pi * s) / (2.0 + np.cos(2.0 * np.pi * s)),
               np.sqrt(2.0) * rmsh.lmsh.parameters['b'] * np.pi * np.cos(2.0 * np.pi * s) - np.sqrt(2.0) * rmsh.lmsh.parameters['a'] * np.pi * np.cos(2.0 * np.pi * s) * np.sin(2.0 * np.pi * s) / (2.0 + np.cos(2.0 * np.pi * s))**2 + np.sqrt(2.0) * rmsh.lmsh.parameters['a'] * np.pi * np.sin(2.0 * np.pi * s) / (2.0 + np.cos(2.0 * np.pi * s))
           ])