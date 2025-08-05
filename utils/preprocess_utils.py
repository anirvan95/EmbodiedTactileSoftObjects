import numpy as np


def normalize(data, min_val=-100, max_val=500):
    normalized_data = (data - min_val) / (max_val - min_val) * (255 - 0) + 0
    return normalized_data


def normalize_to_255(matrix):
    shape = matrix.shape
    # Find the min and max values of the matrix
    axes_to_normalize = tuple(range(len(shape) - 1))

    # Compute min and max across these axes
    min_val = np.min(matrix, axis=axes_to_normalize, keepdims=True)
    max_val = np.max(matrix, axis=axes_to_normalize, keepdims=True)

    # Avoid division by zero
    denominator = max_val - min_val
    denominator[denominator == 0] = 1  # Prevent division by zero

    # Normalize the matrix between 0 and 1
    norm_matrix = (matrix - min_val) / denominator
    # Scale to 0-255
    norm_matrix_255 = norm_matrix * 255
    return norm_matrix_255.astype(np.uint8)


def convert_angles(degrees):
    radians = np.deg2rad(degrees)
    wrapped_angles = np.mod(radians + np.pi, 2 * np.pi) - np.pi
    wrapped_angles = np.where(wrapped_angles > np.pi / 2, wrapped_angles - np.pi, wrapped_angles)
    wrapped_angles = np.where(wrapped_angles < -np.pi / 2, wrapped_angles + np.pi, wrapped_angles)

    return wrapped_angles


def quaternion_to_euler(q):
    if q.shape[1] != 4:
        raise ValueError("Input quaternion must have shape (n, 4).")

    # Extract components from the quaternions
    w = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]
    # Normalize the quaternions
    norms = np.sqrt(w ** 2 + x ** 2 + y ** 2 + z ** 2)
    norms[norms == 0] = 1  # Avoid division by zero for any zero quaternions
    w /= norms
    x /= norms
    y /= norms
    z /= norms
    yaw = np.arctan2(2 * (y * z + w * x), w ** 2 - x ** 2 - y ** 2 + z ** 2)
    pitch = np.arcsin(2 * (w * y - x * z))
    roll = np.zeros_like(pitch)  # Initialize roll with zeros
    mask = np.abs(pitch) < np.pi / 2  # Mask for valid pitch values
    roll[mask] = np.arctan2(2 * (x[mask] * y[mask] + w[mask] * z[mask]),
                            w[mask] ** 2 + x[mask] ** 2 - y[mask] ** 2 - z[mask] ** 2)

    euler_angles = np.vstack((yaw, pitch, roll)).T  # Transpose to get shape (n, 3)
    return np.rad2deg(euler_angles)