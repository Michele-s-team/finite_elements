import colorama as col
from fenics import *
from matplotlib.path import Path
import numpy as np
import sys
import ufl as ufl

import constants.utils as const

i, j = ufl.indices(2)

'''
normalize a vector in any dimemnsion according to its Euclidean norm

Input values
    - `v`: [v_0, v_1, ... ] the vector 

Return values
    - v/|v| if |v| !=0. If |v| = 0, nothing is returned, an error message is printed, and the code is aborted
'''
def normalize(v):

    norm = np.linalg.norm(v)

    if norm != 0: 

        result = v/norm

    else:

        print(f'{col.Fore.RED}Error!! normalizing a vector with zero norm.{col.Fore.RESET}')
        sys.exit(1)

    return result



'''
check whether a point lies on the line between two other points
Input values: 
    * Mandatory:
        - 'p': the point [p_x, p_y, p_z]
        - 'a', 'b': the two points defining the line [a_x, a_y, a_z], [b_x, b_y, b_z]
    * Optional: 
        - 'epsilon': the tolerance to check that p sits on the infinite line that goes through a and b
        
Return values: 
    - True if the  points lies on the line, False otherwise 

'''
def between_points(p, a, b,
                   epsilon = const.epsilon):

    dr = np.subtract(b, a)
    dr_norm = np.linalg.norm(dr)

    dr_normalized = dr/dr_norm

    p_minus_a = np.subtract(p, a)

    # check that p lies on the inifinite line that goes through a and b, and that, on that it lies on the portion of that line that is between a and b
    if (np.linalg.norm(np.subtract(p_minus_a, np.dot(p_minus_a, dr_normalized) * dr_normalized)) < epsilon) and (0 <= np.dot(p_minus_a, dr_normalized) <= dr_norm):

        return True
    
    else: 
       
        return False
    
'''
check whether a point is in the region delimited by a polygon
Input values: 
    - 'x': [X, Y] the coordinates of the point
    - 'polygon_coordinates': [[p0x, p0y], [p1x, p1y], ..., ] the coordinates of the points of the polygon. The last point of polygon_coordinates does not coincide with the first point, i.e., len(polygon_coordinates) = [number of vertices of the polygon]
Return values: 
    - 'True' ('False') if x belongs (does not belong to the polygon)
'''

def in_polygon(x, polygon_coordinates):

    return Path(polygon_coordinates).contains_points([x])[0]


'''
compute the aspect ratio of a polygon in two dimensions
Input values: 
    - `polygon_coordinates`: [[p_0_x, p_0_y], [p_1_x, p_1_y], ...] the coordinates of the points of the polygon (the last point is not equal to the first)

Return values: 
    - the aspect ratio ([maximal y coordinate] - [minimal y coordinate])/([maximal x coordinate] - [minimal x coordinate])
'''

def aspect_ratio(polygon_coordinates):

    coord_x = [polygon_coordinates[i][0] for i in range(len(polygon_coordinates))]
    coord_y = [polygon_coordinates[i][1] for i in range(len(polygon_coordinates))]

    return (np.max(coord_y) - np.min(coord_y))/(np.max(coord_x) - np.min(coord_x))


'''
compute a list of cumulative arc length along a sequence of segments
Input values: 
    - `coordinates`: [[p_0_x, p_0_y, ...], [p_1_x, p_1_y, ...]], the list of coordinates of the points describing the sequence of segments
Return values: 
    - `arc_length_tab`: [s_0 = 0, s_1, s_2, ...], where s_i is the cumulative arc length along the sequence of segments, computed from p_0 to p_i included

'''
def arc_length_tab(coordinates):

    arc_length = 0
    arc_length_tab = [0]

    for i in range(1, len(coordinates)):

        arc_length += np.linalg.norm(np.subtract(coordinates[i], coordinates[i-1]))
        arc_length_tab.append(arc_length)

    return arc_length_tab


'''
return the orthogonal component of a vector with respect to a direction

Input values: 
    - `x`: the vector which will be orthogonalized
    - `n`: the direction (a vector normalized to unity)
Return values: 
    - x - (x.n)*n

'''
def orthogonal(x, n):

    return as_tensor(x[j] - (x[i]*n[i])*n[j], (j))