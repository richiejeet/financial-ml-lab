def main() -> None:
    import numpy as np
    import pandas as pd
    import sklearn

    _ = np.array([1, 2, 3])
    _ = pd.DataFrame({"a": [1, 2]})
    _ = sklearn.__version__
    print("smoke ok")


if __name__ == "__main__":
    main()
