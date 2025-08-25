def get_center_of_box (bbox):
    """
    Calculate the center of a bounding box.
    
    Args:
        box (list): A list containing the coordinates of the bounding box in the format [x1, y1, x2, y2].
    
    Returns:
        tuple: A tuple containing the x and y coordinates of the center of the bounding box.
    """
    x1, y1, x2, y2 = bbox
    center_x = int((x1 + x2) / 2)
    center_y = int((y1 + y2) / 2)
    return (center_x, center_y)

def get_bbox_width(bbox):
    """
    Calculate the width of a bounding box.
    
    Args:
        bbox (list): A list containing the coordinates of the bounding box in the format [x1, y1, x2, y2].
    
    Returns:
        int: The width of the bounding box.
    """
    return bbox[2] - bbox[0]

def measure_distance(point1, point2):
    
    return ((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2) ** 0.5

