
import os

def check_labels(directory, nc):
    """
    Checks the format and values of label files in a directory.

    Args:
        directory (str): The path to the directory containing label files.
        nc (int): The number of classes.
    """
    invalid_files = []
    for filename in os.listdir(directory):
        if filename.endswith(".txt"):
            filepath = os.path.join(directory, filename)
            with open(filepath, "r") as f:
                for i, line in enumerate(f):
                    parts = line.strip().split()
                    if not parts:
                        continue

                    # Check class index
                    try:
                        class_index = int(parts[0])
                        if not (0 <= class_index < nc):
                            invalid_files.append(
                                f"{filepath}: line {i+1}: Invalid class index {class_index}"
                            )
                            continue
                    except ValueError:
                        invalid_files.append(
                            f"{filepath}: line {i+1}: Class index is not an integer"
                        )
                        continue

                    # Check coordinates
                    try:
                        coords = [float(p) for p in parts[1:]]
                        if not all(0.0 <= c <= 1.0 for c in coords):
                            invalid_files.append(
                                f"{filepath}: line {i+1}: Coordinates out of range [0.0, 1.0]"
                            )
                    except ValueError:
                        invalid_files.append(
                            f"{filepath}: line {i+1}: Coordinates are not floats"
                        )

    if invalid_files:
        print("Invalid label files found:")
        for error in invalid_files:
            print(error)
    else:
        print(f"All label files in {directory} are valid.")

if __name__ == "__main__":
    # Check train labels
    check_labels("/home/wdzjl/ultralytics/datasets/train/labels", 9)
    # Check valid labels
    check_labels("/home/wdzjl/ultralytics/datasets/valid/labels", 9)
    # Check test labels
    check_labels("/home/wdzjl/ultralytics/datasets/test/labels", 9)
