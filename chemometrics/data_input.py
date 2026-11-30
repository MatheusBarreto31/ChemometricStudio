
from typing import Tuple, Optional, List, Dict, Any, Set
from collections import Counter
import numpy as np
import os
import csv
import pandas as pd
from datetime import datetime
import re
from chemometrics.input_parsing import parse_numeric_spec

try:
    from execution_reporting import emit_execution_warning
except ImportError:
    def emit_execution_warning(code: Optional[str] = None, text: str = "", details: Optional[Dict[str, Any]] = None) -> None:
        return


def _load_file(path: str, separator: Optional[str], num_headlines: int, num_header_columns: int = 0) -> np.ndarray:
    """Load data from file, supporting text and Excel formats.
    
    Handles empty cells and formatting issues gracefully.
    """
    if path.lower().endswith(('.xlsx', '.xls')):
        # Load Excel file
        df = pd.read_excel(path, header=None, skiprows=num_headlines)
        if num_header_columns > 0:
            df = df.iloc[:, num_header_columns:]

        # Excel cells may contain mixed types or trailing empty rows/columns.
        # Coerce to numeric and trim fully empty margins to reduce downstream warnings.
        df = df.apply(pd.to_numeric, errors='coerce')
        df = df.dropna(axis=0, how='all').dropna(axis=1, how='all')
        return df.values
    else:
        # Load text file - use pandas for more robust CSV handling
        try:
            # Map separator names to pandas parameters
            if separator is None:
                # Space-separated or whitespace
                sep = r'\s+'  # One or more whitespace characters
            elif separator == ',':
                sep = ','
            elif separator == '\t':
                sep = '\t'
            else:
                sep = separator
            
            # Use pandas to read, which handles edge cases better
            df = pd.read_csv(path, sep=sep, header=None, skiprows=num_headlines,
                           engine='python', na_values=['', ' '], 
                           skip_blank_lines=True)

            if num_header_columns > 0:
                df = df.iloc[:, num_header_columns:]
            
            # Convert to numeric, replacing any remaining non-numeric values
            df = df.apply(pd.to_numeric, errors='coerce')
            
            # Keep NaN values as-is for later handling by preprocessing functions
            return df.values
        except Exception as e:
            # Fallback to numpy loadtxt
            print(f"Warning: pandas read failed, falling back to numpy: {e}")
            arr = np.loadtxt(path, delimiter=separator, skiprows=num_headlines)
            if num_header_columns > 0:
                if np.asarray(arr).ndim == 1:
                    arr = np.asarray(arr)[num_header_columns:]
                else:
                    arr = np.asarray(arr)[:, num_header_columns:]
            return arr


def _is_auto_detect_value(value: Any) -> bool:
    """Return True when a user value indicates automatic detection."""
    if value is None:
        return True
    text = str(value).strip().lower()
    return text in {
        "",
        "auto detect",
        "autodetect",
        "auto",
        "detecção automática",
        "detecao automatica",
        "automático",
        "automatico"
    }


def _normalize_separator_choice(choice: Any) -> str:
    """Normalize UI separator labels to internal tokens."""
    normalized = str(choice).strip().lower()
    mapping = {
        "comma": "comma",
        "vírgula": "comma",
        "virgula": "comma",
        "tabs": "tabs",
        "tabulações": "tabs",
        "tabulacoes": "tabs",
        "spaces": "spaces",
        "espaços": "spaces",
        "espacos": "spaces",
        "auto detect": "auto detect",
        "autodetect": "auto detect",
        "detecção automática": "auto detect",
        "detecao automatica": "auto detect"
    }
    return mapping.get(normalized, normalized)


def _detect_separator(data_paths: List[str]) -> str:
    """Detect file separator among comma, tabs, or spaces using first available file."""
    if not data_paths:
        return "comma"

    first_path = data_paths[0]
    if str(first_path).lower().endswith((".xlsx", ".xls")):
        return "comma"

    try:
        with open(first_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                if '\t' in stripped:
                    return "tabs"
                if ',' in stripped:
                    return "comma"
                return "spaces"
    except Exception:
        return "comma"

    return "comma"


def _is_numeric_token(token: Any) -> bool:
    """Check whether token can be interpreted as numeric."""
    if token is None:
        return False
    text = str(token).strip()
    if text == "":
        return False
    try:
        float(text)
        return True
    except Exception:
        return False


def _detect_header_rows(path: str, separator: Optional[str]) -> int:
    """Detect number of non-data header rows before first numeric row."""
    if path.lower().endswith((".xlsx", ".xls")):
        try:
            df = pd.read_excel(path, header=None, nrows=60)
        except Exception:
            return 0

        for idx, row in df.iterrows():
            values = [v for v in row.tolist() if str(v).strip() != "" and str(v).strip().lower() != "nan"]
            if not values:
                continue
            numeric_count = sum(1 for v in values if _is_numeric_token(v))
            if numeric_count / max(len(values), 1) >= 0.6:
                return int(idx)
        return 0

    split_pattern = None
    if separator is None:
        split_pattern = r'\s+'

    try:
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            for idx, line in enumerate(f):
                stripped = line.strip()
                if not stripped:
                    continue
                if split_pattern is not None:
                    tokens = [tok for tok in re.split(split_pattern, stripped) if tok]
                elif separator == '\t':
                    tokens = [tok.strip() for tok in stripped.split('\t') if tok.strip()]
                elif separator == ',':
                    tokens = [tok.strip() for tok in stripped.split(',') if tok.strip()]
                else:
                    tokens = [tok.strip() for tok in stripped.split() if tok.strip()]

                if not tokens:
                    continue
                numeric_count = sum(1 for tok in tokens if _is_numeric_token(tok))
                if numeric_count / max(len(tokens), 1) >= 0.6:
                    return idx
    except Exception:
        return 0

    return 0


def _detect_header_columns(path: str, separator: Optional[str], num_headlines: int) -> int:
    """Detect number of leading non-numeric columns in data rows."""
    candidates: List[int] = []

    if path.lower().endswith((".xlsx", ".xls")):
        try:
            df = pd.read_excel(path, header=None, skiprows=num_headlines, nrows=80)
        except Exception:
            return 0

        for _, row in df.iterrows():
            tokens = [str(v).strip() for v in row.tolist()]
            while tokens and tokens[-1] == "":
                tokens.pop()
            if not tokens:
                continue

            first_numeric_idx = next((i for i, tok in enumerate(tokens) if _is_numeric_token(tok)), None)
            if first_numeric_idx is None:
                continue
            candidates.append(int(first_numeric_idx))
            if len(candidates) >= 30:
                break
    else:
        split_pattern = None
        if separator is None:
            split_pattern = r'\s+'

        try:
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                for idx, line in enumerate(f):
                    if idx < num_headlines:
                        continue
                    stripped = line.strip()
                    if not stripped:
                        continue

                    if split_pattern is not None:
                        tokens = [tok for tok in re.split(split_pattern, stripped) if tok]
                    elif separator == '\t':
                        tokens = [tok.strip() for tok in stripped.split('\t')]
                    elif separator == ',':
                        tokens = [tok.strip() for tok in stripped.split(',')]
                    else:
                        tokens = [tok.strip() for tok in stripped.split()]

                    while tokens and tokens[-1] == "":
                        tokens.pop()
                    if not tokens:
                        continue

                    first_numeric_idx = next((i for i, tok in enumerate(tokens) if _is_numeric_token(tok)), None)
                    if first_numeric_idx is None:
                        continue

                    candidates.append(int(first_numeric_idx))
                    if len(candidates) >= 30:
                        break
        except Exception:
            return 0

    if not candidates:
        return 0

    return Counter(candidates).most_common(1)[0][0]


def _parse_delimited_labels(text: Any) -> List[str]:
    """Parse labels separated by comma, tab, or spaces."""
    if text is None:
        return []
    tokens = [token.strip() for token in re.split(r'[\t,\s]+', str(text).strip()) if token.strip()]
    return tokens


def _load_y_labels_from_file(y_path: str, separator: Optional[str], num_headlines: int = 0, num_header_columns: int = 0) -> List[str]:
    """Read first Y-data row as labels (comma/tab/space separated)."""
    if not y_path:
        return []

    if y_path.lower().endswith(('.xlsx', '.xls')):
        try:
            df = pd.read_excel(y_path, header=None, skiprows=num_headlines, nrows=1, dtype=str)
            if df.empty:
                return []
            tokens = [str(v).strip() for v in df.iloc[0].tolist()]
            if num_header_columns > 0:
                tokens = tokens[num_header_columns:]
            return [tok for tok in tokens if tok]
        except Exception:
            return []

    try:
        with open(y_path, 'r', encoding='utf-8', errors='ignore') as f:
            data_lines = f.readlines()[num_headlines:]
    except Exception:
        return []

    for line in data_lines:
        stripped = line.strip()
        if not stripped:
            continue

        if separator is None:
            tokens = re.split(r'\s+', stripped)
        elif separator == '\t':
            tokens = stripped.split('\t')
        elif separator == ',':
            tokens = stripped.split(',')
        else:
            # Fallback for unexpected separators: still support comma/tab/space tokens.
            tokens = re.split(r'[\t,\s]+', stripped)

        tokens = [token.strip() for token in tokens]
        if num_header_columns > 0:
            tokens = tokens[num_header_columns:]
        return [tok for tok in tokens if tok]

    return []


def _is_monotonic_numeric_column(values: np.ndarray) -> bool:
    """Return True when numeric column is monotonic increasing/decreasing."""
    if values is None:
        return False
    try:
        arr = np.asarray(values, dtype=float)
    except Exception:
        return False
    arr = arr[np.isfinite(arr)]
    if arr.size < 3:
        return False
    diffs = np.diff(arr)
    return bool(np.all(diffs >= 0) or np.all(diffs <= 0))


def _columns_equal_with_nans(a: np.ndarray, b: np.ndarray, atol: float = 1e-8) -> bool:
    """Return True when two numeric columns are equal within tolerance, treating NaNs as equal."""
    if a is None or b is None:
        return False
    try:
        arr_a = np.asarray(a, dtype=float).reshape(-1)
        arr_b = np.asarray(b, dtype=float).reshape(-1)
    except Exception:
        return False
    if arr_a.shape != arr_b.shape:
        return False
    return bool(np.allclose(arr_a, arr_b, atol=atol, equal_nan=True))


def _resolve_padding_value(s_padding_type: Any) -> float:
    """Resolve padding strategy token into a numeric fill value."""
    token = str(s_padding_type).strip().lower()
    if token in {"zeroes", "zeros", "zero", "0"}:
        return 0.0
    return float("nan")


def _pad_samples_to_common_shape(samples: List[np.ndarray], pad_value: float) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Pad samples to a common shape.

    Returns:
        padded_tensor: stacked tensor in sample-first layout.
        real_data_mask: boolean mask when padding is required, otherwise None.
    """
    if not samples:
        return np.empty((0,), dtype=float), None

    numeric_samples = [np.asarray(sample, dtype=float) for sample in samples]
    sample_ndim = int(numeric_samples[0].ndim)
    if any(int(sample.ndim) != sample_ndim for sample in numeric_samples):
        raise ValueError("All multiway samples must have the same number of dimensions")

    sample_shapes = [tuple(sample.shape) for sample in numeric_samples]
    reference_shape = sample_shapes[0]
    if all(shape == reference_shape for shape in sample_shapes):
        # Homogeneous shapes: direct stack with no mask to avoid unnecessary memory use.
        return np.stack(numeric_samples, axis=0), None

    max_shape = tuple(max(sample.shape[axis] for sample in numeric_samples) for axis in range(sample_ndim))
    tensor_shape = (len(numeric_samples),) + max_shape

    padded_tensor = np.full(tensor_shape, pad_value, dtype=float)
    real_data_mask = np.zeros(tensor_shape, dtype=bool)

    for sample_idx, sample in enumerate(numeric_samples):
        sample_slices = tuple(slice(0, dim) for dim in sample.shape)
        target_index = (sample_idx,) + sample_slices
        padded_tensor[target_index] = sample
        real_data_mask[target_index] = True

    return padded_tensor, real_data_mask


def _looks_like_xy_matrix(arr: np.ndarray) -> bool:
    """Identify XY-matrix layout: odd columns are repeated X axis, even columns are Y values."""
    if arr is None or arr.ndim != 2:
        return False

    # Ignore columns that are entirely non-numeric/empty (e.g., trailing delimiters in CSV exports).
    try:
        numeric_arr = np.asarray(arr, dtype=float)
    except Exception:
        return False
    finite_col_mask = np.any(np.isfinite(numeric_arr), axis=0)
    if not np.any(finite_col_mask):
        return False
    numeric_arr = numeric_arr[:, finite_col_mask]

    rows, cols = numeric_arr.shape
    if rows < 2 or cols < 4 or cols % 2 != 0:
        return False

    x_cols = numeric_arr[:, 0::2]
    if x_cols.shape[1] < 2:
        return False

    first_x = x_cols[:, 0]
    if not all(_columns_equal_with_nans(first_x, x_cols[:, idx]) for idx in range(1, x_cols.shape[1])):
        return False

    return _is_monotonic_numeric_column(first_x)


def _infer_data_type(data_paths: List[str], separator: Optional[str], num_headlines: int, num_header_columns: int, nway_flag: int) -> str:
    """Infer a suitable data type based on first data file shape/content."""
    if not data_paths:
        return "x_matrix"

    try:
        data = _load_file(data_paths[0], separator, num_headlines, num_header_columns)
    except Exception:
        return "x_matrix"

    if data is None:
        return "x_matrix"

    arr = np.asarray(data)
    if arr.ndim == 0:
        return "x_vector"
    if arr.ndim == 1:
        return "x_vector"

    rows, cols = arr.shape[0], arr.shape[1] if arr.shape[1:] else 1
    if rows <= 1:
        if cols <= 1:
            return "x_vector"
        if cols == 2:
            return "xy_vector"
        if cols == 3:
            return "xyz_vector"
        return "x_vector"

    if cols <= 1:
        return "x_vector"

    first_col_monotonic = _is_monotonic_numeric_column(arr[:, 0])
    if cols == 2 and first_col_monotonic:
        return "xy_vector"
    if nway_flag > 1 and cols == 3 and first_col_monotonic and _is_monotonic_numeric_column(arr[:, 1]):
        return "xyz_vector"

    if nway_flag == 2 and _looks_like_xy_matrix(arr):
        return "xy_matrix"

    return "x_matrix"


def _calculate_correlation_matrix(X: np.ndarray) -> np.ndarray:
    """Calculate Pearson correlation matrix for first-order (2D) data.
    
    Args:
        X: 2D array of shape (n_samples, n_variables)
        
    Returns:
        Correlation matrix of shape (n_variables, n_variables)
    """
    if X.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {X.shape}")
    
    # Handle cases where X has NaN or is not numeric
    X_clean = np.asarray(X, dtype=float)

    # np.corrcoef emits divide/invalid warnings for all-NaN or zero-variance columns.
    # In those cases correlation is undefined, so we keep NaN values without warning spam.
    with np.errstate(divide='ignore', invalid='ignore'):
        corr_matrix = np.corrcoef(X_clean.T)

    corr_matrix = np.asarray(corr_matrix, dtype=float)
    corr_matrix[~np.isfinite(corr_matrix)] = np.nan
    
    # If single variable, corrcoef returns scalar; convert to 2D array
    if corr_matrix.ndim == 0:
        corr_matrix = np.array([[corr_matrix]])
    
    return corr_matrix


def load_data(d_specs_separator: str = "Auto detect", d_specs_headlines: str = "", d_specs_headcolumns: str = "", d_specs_type: str = "Auto detect", d_specs_dimensions: Optional[List[str]] = None,
              data_path: Optional[List[str]] = None, nway_flag: int = 1, y_path: Optional[str] = None,
              var_path: Optional[List[str]] = None, smp_path: Optional[str] = None,
              transpose: bool = False, axis_info: Optional[List[str]] = None, reshape_order: str = 'F',
              dim_labels: Optional[List[str]] = None, axis_nature: Optional[List[str]] = None, scale_type: Optional[List[str]] = None,
              multi_file_per_sample: bool = False, num_samples: Optional[int] = None,
              s_padding_type: str = "NaN",
              y_from_x: bool = False, class_from_x: bool = False, smp_from_x: bool = False,
              y_labels: str = "", y_labels_from_file: bool = False,
              y_columns: str = "", class_columns: str = "", smp_column: str = "",
              cdata_path: Optional[str] = None,
              source_metadata_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
              translation_keys: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[List[List[str]]], List[str], Optional[List[np.ndarray]], List[str], List[str], Optional[List[Any]], List[str], Dict[str, Dict[str, Any]], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Load and organize chemometrics data.

    Supports text files (CSV, TSV, space-separated) and Excel files (.xlsx, .xls).

    Args:
        d_specs_separator: Separator type ('comma', 'tabs', 'spaces') or auto-detect token
        d_specs_headlines: Number of header rows to skip, or empty/auto-detect token
        d_specs_headcolumns: Number of leading header columns to skip, or empty/auto-detect token
        d_specs_type: Data type ('x_vector', 'xy_vector', 'x_matrix', etc.) or auto-detect token
        d_specs_dimensions: List of dimensions for reshaping (or comma-separated string)
        data_path: List of paths to X data files (text or Excel, defaults to None)
        nway_flag: Number of ways (1 for 1D/2D, 2+ for multi-way, defaults to 1)
        y_path: Optional path to Y data file (text or Excel)
        var_path: Optional list of paths to axis labels files (one per dimension, based on nway_flag)
        smp_path: Optional path to sample labels file (text)
        transpose: Whether to transpose data (defaults to False)
        axis_info: Optional axis ranges (e.g., ["100 200", ""]) or semicolon-separated string;
            empty entries use the default index axis and labels for that dimension;
            each range is 'start end', 'start-end', or 'start:end' (supports scientific notation and negative values)
        reshape_order: Reshape order for multiway data - 'F' (Fortran/MATLAB column-major, default) or 'C' (C row-major)
        dim_labels: Optional list of dimension names or comma-separated string
        axis_nature: Optional list describing axis nature for each dimension ('Continuous' or 'Discrete')
        scale_type: Optional list of scale types for axis generation ('Linear', 'Log10', 'Log2', 'Ln')
        multi_file_per_sample: If True, each sample consists of multiple files (only for nway_flag >= 3)
        num_samples: Number of samples when using multi_file_per_sample mode (files divided equally)
        s_padding_type: Padding strategy for nway_flag >= 2 when sample shapes differ ('NaN' or 'Zeroes')
        y_from_x: If True, extract Y data from the X file using y_columns (only for x_matrix, nway_flag=1)
        class_from_x: If True, extract class labels from the X file using class_columns (only for x_matrix, nway_flag=1)
        smp_from_x: If True, extract sample labels from a single column in the X file (only for x_matrix, nway_flag=1)
        y_labels: Optional manual Y-column labels (comma/tab/space separated)
        y_labels_from_file: If True, read Y-column labels from first row of y_path and skip that row in Y data
        y_columns: Column spec string for Y extraction (1-based; supports ranges like '1:4', '1-4', '2:2:6')
        class_columns: Column spec string for class label extraction (same format as y_columns)
        smp_column: Single column number (1-based integer) whose string values become sample labels
        cdata_path: Optional path to classification data file (one row per sample; supports multi-column labels)
        source_metadata_overrides: Optional mapping of absolute file paths to pre-recorded metadata

    Returns:
        X_cal: X data array
        Y_cal: Y data array or None
        axis_t_info: List of string lists containing axis text labels for each dimension
        smp_cal: Sample labels
        axis_n_info: List of axis vectors matching data dimensions or None
        axis_nature: List describing axis nature for each dimension
        dim_labels: List of dimension labels
        class_data_cal: List of class labels (or list of class-label rows for multi-layer files) or None
        y_labels: List of resolved Y labels used for Y columns
        cal_metadata: Dict with per-sample metadata extracted from source files
        correlation_matrix: Correlation matrix (nway_flag==1) or None (2D array of shape (n_variables, n_variables))
        cal_s_mask: Boolean mask for X_cal indicating real (non-padding) positions; None for nway_flag == 1
    """
    normalized_data_paths = _normalize_data_path(data_path)

    # Parse d_specs parameters (with optional auto-detect)
    separator_choice = _normalize_separator_choice(d_specs_separator)
    if _is_auto_detect_value(separator_choice):
        separator_choice = _detect_separator(normalized_data_paths)

    separator_map = {"comma": ",", "spaces": None, "tabs": "\t"}
    separator = separator_map.get(separator_choice, ",")

    if _is_auto_detect_value(d_specs_headlines):
        num_headlines = _detect_header_rows(normalized_data_paths[0], separator) if normalized_data_paths else 0
    else:
        num_headlines = int(d_specs_headlines)

    if _is_auto_detect_value(d_specs_headcolumns):
        num_headcolumns = _detect_header_columns(normalized_data_paths[0], separator, num_headlines) if normalized_data_paths else 0
    else:
        num_headcolumns = int(d_specs_headcolumns)
    num_headcolumns = max(0, num_headcolumns)

    if _is_auto_detect_value(d_specs_type):
        data_type = _infer_data_type(normalized_data_paths, separator, num_headlines, num_headcolumns, nway_flag)
    else:
        data_type = d_specs_type
    
    # Normalize d_specs_dimensions to string (handle both string and list inputs)
    dimensions = None
    if d_specs_dimensions:
        if isinstance(d_specs_dimensions, str):
            dimensions = d_specs_dimensions if d_specs_dimensions.strip() else None
        elif isinstance(d_specs_dimensions, list):
            # Join list with commas to create comma-separated string
            dims = [str(d).strip() for d in d_specs_dimensions if d]
            dimensions = ",".join(dims) if dims else None

    # Normalize var_path to list (handle both string and list inputs)
    var_path_list = None
    if var_path:
        if isinstance(var_path, str):
            # Parse from semicolon-separated string
            var_path_list = [p.strip() for p in var_path.split(';') if p.strip()]
        elif isinstance(var_path, list):
            var_path_list = [p.strip() if isinstance(p, str) else p for p in var_path]

    # Normalize scale_type to list (handle both string and list inputs)
    scale_type_list = None
    if scale_type:
        if isinstance(scale_type, str):
            # Parse from comma-separated string
            scale_type_list = [s.strip() for s in scale_type.split(',') if s.strip()]
        elif isinstance(scale_type, list):
            scale_type_list = [s.strip() if isinstance(s, str) else s for s in scale_type]

    axis_nature_list = _normalize_axis_nature(axis_nature, nway_flag)

    # Normalize axis_info to list (handle both string and list inputs)
    axis_info_list = None
    if axis_info:
        if isinstance(axis_info, str):
            # Parse from semicolon-separated string
            axis_info_list = [a.strip() for a in axis_info.split(';')]
        elif isinstance(axis_info, list):
            axis_info_list = [a.strip() if isinstance(a, str) else a for a in axis_info]

    sample_paths = None
    cal_s_mask: Optional[np.ndarray] = None
    pad_value = _resolve_padding_value(s_padding_type)
    # These may be populated by auxiliary extraction from X
    extracted_Y: Optional[np.ndarray] = None
    extracted_class: Optional[List[Any]] = None
    extracted_smp: Optional[List[str]] = None
    resolved_y_labels: List[str] = _parse_delimited_labels(y_labels)

    # Determine whether to use column-extraction mode (y_from_x / class_from_x / smp_from_x)
    use_extraction = (
        (y_from_x or class_from_x or smp_from_x)
        and data_type == "x_matrix"
        and nway_flag == 1
        and not multi_file_per_sample
    )

    # Load X data - check if multi_file_per_sample mode is enabled
    if multi_file_per_sample and nway_flag >= 3 and data_path and num_samples:
        # Multi-file per sample mode: divide files equally among samples
        file_list = normalized_data_paths
        
        if len(file_list) % num_samples != 0:
            raise ValueError(f"Cannot divide {len(file_list)} files equally among {num_samples} samples")
        
        files_per_sample = len(file_list) // num_samples
        sample_paths = [file_list[i * files_per_sample:(i + 1) * files_per_sample] 
                        for i in range(num_samples)]
        
        X, cal_s_mask = _load_x_multifile_per_sample(sample_paths, separator, num_headlines, num_headcolumns, data_type,
                                 dimensions, nway_flag, transpose, reshape_order, pad_value)
        row_counts = []
        # Generate sample labels from sample indices if no smp_path provided
        if smp_path is None:
            smp_labels = [f"Sample_{i+1}" for i in range(num_samples)]
        else:
            smp_labels = _load_labels(smp_path)
    elif use_extraction:
        # Extraction mode: pull Y and/or class and/or smp columns directly from the X file(s)
        y_col_indices = _parse_column_spec(y_columns) if y_from_x else []
        class_col_indices = _parse_column_spec(class_columns) if class_from_x else []
        smp_col_idx: Optional[int] = None
        if smp_from_x and str(smp_column).strip():
            try:
                val = int(str(smp_column).strip()) - 1  # convert to 0-based
                smp_col_idx = val if val >= 0 else None
            except ValueError:
                smp_col_idx = None

        X, extracted_Y, extracted_class, extracted_smp, row_counts = _load_x_matrix_with_extraction(
            normalized_data_paths, separator, num_headlines, num_headcolumns, transpose,
            y_col_indices, class_col_indices, smp_col_idx
        )
        # Load sample labels: extracted column wins, then explicit file, then auto-generated
        if smp_from_x and extracted_smp is not None:
            smp_labels = extracted_smp
        elif smp_path is not None:
            smp_labels = _load_labels(smp_path)
        else:
            smp_labels = _generate_row_labels(normalized_data_paths, row_counts)
    else:
        # Standard loading mode
        X, row_counts, cal_s_mask = _load_x_data(
            normalized_data_paths,
            separator,
            num_headlines,
            num_headcolumns,
            data_type,
            dimensions,
            transpose,
            nway_flag,
            reshape_order,
            pad_value,
        )
        # Load sample labels
        if smp_path is None:
            if nway_flag == 1 and data_type == "x_matrix":
                smp_labels = _generate_row_labels(normalized_data_paths, row_counts)
            else:
                smp_labels = _generate_sample_labels(normalized_data_paths)
        else:
            smp_labels = _load_labels(smp_path)

    # Load Y data
    # Prefer extraction result; fall back to y_path when y_from_x is not active.
    # Y files can use a different separator than X files, so we detect/retry for Y.
    if use_extraction and y_from_x:
        Y = extracted_Y
    else:
        Y = None
        if y_path:
            y_separator = separator
            y_num_headlines = 1 if bool(y_labels_from_file) else 0

            # When separator is auto-detected from X, detect independently for Y.
            if _is_auto_detect_value(d_specs_separator):
                y_sep_choice = _detect_separator([y_path])
                y_separator = separator_map.get(y_sep_choice, y_separator)

            if bool(y_labels_from_file):
                resolved_y_labels = _load_y_labels_from_file(y_path, y_separator, 0, 0)

            Y = _load_y_data(y_path, y_separator, y_num_headlines, 0)

            # If parsing produced no finite numeric values, retry once using Y-specific detection.
            # This covers mixed workflows where X and Y files use different delimiters.
            if Y is not None:
                try:
                    y_arr = np.asarray(Y, dtype=float)
                    has_finite = bool(np.isfinite(y_arr).any())
                except Exception:
                    has_finite = False

                if not has_finite:
                    y_sep_choice = _detect_separator([y_path])
                    y_separator_retry = separator_map.get(y_sep_choice, y_separator)
                    if y_separator_retry != y_separator:
                        if bool(y_labels_from_file):
                            resolved_y_labels = _load_y_labels_from_file(y_path, y_separator_retry, 0, 0)
                        Y_retry = _load_y_data(y_path, y_separator_retry, y_num_headlines, 0)
                        try:
                            y_retry_arr = np.asarray(Y_retry, dtype=float)
                            if bool(np.isfinite(y_retry_arr).any()):
                                Y = Y_retry
                        except Exception:
                            pass

    if Y is not None and not bool(y_labels_from_file):
        expected_y_rows = int(len(smp_labels)) if smp_labels is not None else None
        Y, dropped_header_row = _drop_leading_nan_header_row(Y, expected_y_rows)

    # Load classification data
    # Prefer extraction result; fall back to cdata_path when class_from_x is not active
    if use_extraction and class_from_x:
        class_data = extracted_class
    else:
        class_data = _load_class_data(cdata_path) if cdata_path else None

    if Y is not None:
        y_arr = np.asarray(Y)
        y_cols = int(y_arr.shape[1]) if y_arr.ndim > 1 else 1
        padded: List[str] = []
        for _i in range(y_cols):
            if _i < len(resolved_y_labels) and str(resolved_y_labels[_i]).strip():
                padded.append(str(resolved_y_labels[_i]).strip())
            else:
                padded.append(f"Y{_i + 1}")
        resolved_y_labels = padded

    # Override smp_labels with extracted values when smp_from_x is active and extraction ran
    # (already handled above in the elif use_extraction branch, but guard here in case of future
    #  refactoring that splits the branches differently)
    if use_extraction and smp_from_x and extracted_smp is not None:
        smp_labels = extracted_smp

    # Generate axis information (numerical vectors)
    if axis_info_list and any(axis_info_list):
        # Use provided axis information with scale types
        axis_n_info = _generate_axis_info(axis_info_list, X, scale_type_list)
    else:
        # Generate default axis information (1 to dimension size for each axis)
        axis_n_info = _generate_default_axis_info(X)

    # Load axis text labels from files (axis_t_info)
    axis_t_info = _load_axis_text_info(
        var_path_list,
        smp_labels,
        nway_flag,
        axis_n_info,
        prefer_axis_numeric_labels=[bool(spec) for spec in axis_info_list] if axis_info_list else None,
    )

    # Generate dimension labels
    processed_dim_labels = _generate_dim_labels(dim_labels, nway_flag, translation_keys=translation_keys)

    cal_metadata = _build_sample_metadata(
        smp_labels=smp_labels,
        data_paths=normalized_data_paths,
        row_counts=row_counts,
        nway_flag=nway_flag,
        data_type=data_type,
        multi_file_per_sample=multi_file_per_sample,
        sample_paths=sample_paths,
        source_metadata_overrides=source_metadata_overrides
    )

    if Y is not None and resolved_y_labels:
        y_labels_copy = resolved_y_labels.copy()
        for entry in cal_metadata.values():
            if isinstance(entry, dict):
                entry["y_labels"] = y_labels_copy

    # Calculate correlation matrix for first-order data
    correlation_matrix = None
    if nway_flag == 1 and X is not None:
        try:
            correlation_matrix = _calculate_correlation_matrix(X)
        except Exception as e:
            print(f"Warning: Could not calculate correlation matrix: {e}")
            correlation_matrix = None

    return X, Y, axis_t_info, smp_labels, axis_n_info, axis_nature_list, processed_dim_labels, class_data, resolved_y_labels, cal_metadata, correlation_matrix, cal_s_mask


def _normalize_axis_nature(axis_nature: Optional[List[str]], nway_flag: int) -> List[str]:
    """Normalize axis_nature input to one value per data dimension (default: Continuous)."""
    axis_count = max(int(nway_flag), 0)
    default_values = ["Continuous"] * axis_count

    if not axis_nature:
        return default_values

    if isinstance(axis_nature, str):
        raw_values = [value.strip() for value in axis_nature.split(',') if value.strip()]
    elif isinstance(axis_nature, list):
        raw_values = [str(value).strip() for value in axis_nature if str(value).strip()]
    else:
        return default_values

    normalized_values: List[str] = []
    for value in raw_values[:axis_count]:
        if value.lower() == "discrete":
            normalized_values.append("Discrete")
        else:
            normalized_values.append("Continuous")

    if len(normalized_values) < axis_count:
        normalized_values.extend(["Continuous"] * (axis_count - len(normalized_values)))

    return normalized_values


def _load_x_data(data_path: List[str], separator: Optional[str], num_headlines: int, num_header_columns: int,
                 data_type: str, dimensions: Optional[str], transpose: bool, nway_flag: int,
                 reshape_order: str = 'F', pad_value: float = float('nan')) -> Tuple[np.ndarray, List[int], Optional[np.ndarray]]:
    """Load and organize X data based on nway_flag and data_type."""
    # global nway_flag

    if nway_flag == 1:
        X, row_counts = _load_x_1way(data_path, separator, num_headlines, num_header_columns, data_type, transpose)
        return X, row_counts, None
    else:
        X, s_mask = _load_x_multiway(data_path, separator, num_headlines, num_header_columns, data_type, dimensions,
                                     nway_flag, transpose, reshape_order, pad_value)
        return X, [], s_mask  # No row_counts for multiway


def _load_x_1way(data_path: List[str], separator: Optional[str], num_headlines: int, num_header_columns: int,
                 data_type: str, transpose: bool) -> Tuple[np.ndarray, List[int]]:
    """Load 1-way X data."""
    samples = []
    row_counts = []
    for path in data_path:
        data = _load_file(path, separator, num_headlines, num_header_columns)
        if data_type == "x_vector":
            # Single vector, transpose to row
            sample = data.flatten()
        elif data_type == "xy_vector":
            # Second column
            sample = data[:, 1] if data.ndim > 1 else data
        elif data_type == "xyz_vector":
            # Third column
            sample = data[:, 2] if data.ndim > 1 else data
        elif data_type == "x_matrix":
            # 2D matrix
            sample = data
            if transpose==True:
                sample = sample.T
            row_counts.append(sample.shape[0])
        else:
            raise ValueError(f"Unknown data_type for 1-way: {data_type}")
        samples.append(sample)

    # Concatenate samples
    if data_type == "x_matrix":
        X = np.concatenate(samples, axis=0)
    else:
        X = np.array(samples)
    return X, row_counts


def _load_x_multiway(data_path: List[str], separator: Optional[str], num_headlines: int, num_header_columns: int,
                     data_type: str, dimensions: Optional[str], nway_flag: int, transpose: Optional[bool],
                     reshape_order: str = 'F', pad_value: float = float('nan')) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Load multi-way X data.
    
    Args:
        reshape_order: 'F' for Fortran/MATLAB column-major (default) or 'C' for C row-major
    """
    # global nway_flag

    dims = None
    if dimensions is not None:
        dims = [int(d) for d in dimensions.split(",")]
        if len(dims) != nway_flag:
            raise ValueError(f"Dimensions {dims} don't match nway_flag {nway_flag}")
    elif not (nway_flag == 2 and data_type in ["x_matrix", "xy_matrix"]):
        raise ValueError("Dimensions required for multi-way data unless nway_flag=2 and data_type is x_matrix or xy_matrix")

    samples = []
    for path in data_path:
        data = _load_file(path, separator, num_headlines, num_header_columns)
        if data_type == "x_vector":
            sample = data.flatten()
            # Use specified reshape order (Fortran for MATLAB, C for NumPy default)
            sample = sample.reshape(dims, order=reshape_order)
        elif data_type == "xy_vector":
            sample = data[:, 1] if data.ndim > 1 else data
            # Use specified reshape order (Fortran for MATLAB, C for NumPy default)
            sample = sample.reshape(dims, order=reshape_order)
        elif data_type == "xyz_vector":
            sample = data[:, 2] if data.ndim > 1 else data
            # Use specified reshape order (Fortran for MATLAB, C for NumPy default)
            sample = sample.reshape(dims, order=reshape_order)
        elif data_type == "x_matrix" and nway_flag == 2:
            sample = data
            if dims is None:
                dims = list(data.shape)
        elif data_type == "xy_matrix" and nway_flag == 2:
            sample = data[:, 1::2]  # Every second column starting from second
            if dims is None:
                dims = list(sample.shape)
        else:
            raise ValueError(f"Unknown or invalid data_type for {nway_flag}-way: {data_type}")
        if nway_flag == 2 and transpose==True:
                sample = sample.T
        samples.append(sample)

    # Stack into tensor with sample dimension first, padding heterogeneous sample shapes.
    return _pad_samples_to_common_shape(samples, pad_value)


def _load_x_multifile_per_sample(sample_paths: List[List[str]], separator: Optional[str], num_headlines: int, num_header_columns: int,
                                  data_type: str, dimensions: Optional[str], nway_flag: int,
                                  transpose: Optional[bool], reshape_order: str = 'F',
                                  pad_value: float = float('nan')) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Load multi-way X data where each sample consists of multiple files.
    
    This function handles the case where each sample is stored across multiple files.
    For example, with dimensions [4, 3, 2] (excluding samples):
    - If data_type is vector: expects 4 values per file, 6 files per sample (3*2=6)
      Files fill dimensions from innermost to outermost (last dimension varies slowest)
    - If data_type is matrix: expects 4x3 matrices, 2 files per sample (one for each position in dim 2)
    
    Args:
        sample_paths: List of lists, where each inner list contains file paths for one sample
        separator: File separator character
        num_headlines: Number of header lines to skip
        data_type: Type of data in files ('x_vector', 'xy_vector', 'xyz_vector', 'x_matrix', 'xy_matrix')
        dimensions: Comma-separated dimension sizes (excluding sample dimension)
        nway_flag: Number of dimensions (excluding samples), must be >= 3
        transpose: Whether to transpose data
        reshape_order: 'F' for Fortran/MATLAB column-major (default) or 'C' for C row-major
        
    Returns:
        Tensor with shape (num_samples, dim1, dim2, ..., dimN)
    """
    if dimensions is None:
        raise ValueError("Dimensions are required for multi-file per sample loading")
    
    # Parse dimensions (excluding sample dimension)
    dims = [int(d) for d in dimensions.split(",")]
    if len(dims) != nway_flag:
        raise ValueError(f"Number of dimensions ({len(dims)}) doesn't match nway_flag ({nway_flag})")
    
    # Determine what shape of data each file contains based on data_type
    if data_type in ["x_vector", "xy_vector", "xyz_vector"]:
        # Vector types: each file contains a 1D array
        # The first dimension value tells us how many elements per file
        elements_per_file = dims[0]
        # Remaining dimensions tell us how many files per sample
        files_per_sample = int(np.prod(dims[1:]))
        file_shape = (elements_per_file,)
        # Shape to organize files into (excluding first dim which is from the vector)
        file_organization_shape = dims[1:]
    elif data_type in ["x_matrix", "xy_matrix"]:
        # Matrix types: each file contains a 2D array
        # First two dimensions tell us the matrix shape per file
        matrix_rows = dims[0]
        matrix_cols = dims[1]
        # Remaining dimensions tell us how many files per sample
        files_per_sample = int(np.prod(dims[2:])) if len(dims) > 2 else 1
        file_shape = (matrix_rows, matrix_cols)
        # Shape to organize files into (remaining dims after the matrix)
        file_organization_shape = dims[2:] if len(dims) > 2 else []
    else:
        raise ValueError(f"Unknown data_type for multi-file per sample loading: {data_type}")
    
    samples = []
    
    for sample_idx, file_list in enumerate(sample_paths):
        if not file_list:
            raise ValueError(f"No files provided for sample {sample_idx + 1}")
        
        if len(file_list) != files_per_sample:
            raise ValueError(f"Sample {sample_idx + 1}: expected {files_per_sample} files, got {len(file_list)}")
        
        # Load all files for this sample
        file_data_list = []
        for file_path in file_list:
            raw_data = _load_file(file_path, separator, num_headlines, num_header_columns)
            
            # Extract the relevant data based on data_type
            if data_type == "x_vector":
                data = raw_data.flatten()
            elif data_type == "xy_vector":
                data = raw_data[:, 1] if raw_data.ndim > 1 else raw_data.flatten()
            elif data_type == "xyz_vector":
                data = raw_data[:, 2] if raw_data.ndim > 1 else raw_data.flatten()
            elif data_type == "x_matrix":
                data = raw_data
                if transpose:
                    data = data.T
            elif data_type == "xy_matrix":
                data = raw_data[:, 1::2]  # Every second column starting from second
                if transpose:
                    data = data.T
            
            file_data_list.append(data)
        
        # Organize the files into the sample tensor
        if data_type in ["x_vector", "xy_vector", "xyz_vector"]:
            # For vector types: stack vectors and reshape
            # file_data_list contains vectors of shape (elements_per_file,)
            # We need to arrange them into shape dims
            stacked = np.array(file_data_list)  # Shape: (files_per_sample, elements_per_file)
            
            # Reshape to the target dimensions
            # The organization is: innermost dimensions (last in dims) vary fastest
            # So if dims = [4, 3, 2], with 6 files:
            #   - Files 0-2 are for position 0 of dim 2, files 3-5 are for position 1 of dim 2
            #   - Within each group, file 0 is for pos 0 of dim 1, file 1 is for pos 1 of dim 1, etc.
            
            # Reshape stacked data: (files_per_sample, elements_per_file) -> (dim2, dim3, ..., dim1)
            # Then transpose to get (dim1, dim2, dim3, ...)
            if file_organization_shape:
                # Reshape to (file_organization_shape..., elements_per_file)
                intermediate_shape = list(file_organization_shape) + [elements_per_file]
                sample_tensor = stacked.reshape(intermediate_shape, order=reshape_order)
                # Move the last axis (elements) to the front
                sample_tensor = np.moveaxis(sample_tensor, -1, 0)
            else:
                sample_tensor = stacked.T  # Just transpose if no file organization needed
            
        elif data_type in ["x_matrix", "xy_matrix"]:
            # For matrix types: stack matrices along new dimensions
            # file_data_list contains matrices of shape (matrix_rows, matrix_cols)
            stacked = np.array(file_data_list)  # Shape: (files_per_sample, matrix_rows, matrix_cols)
            
            if file_organization_shape:
                # Reshape: (files_per_sample, rows, cols) -> (file_org_shape..., rows, cols)
                intermediate_shape = list(file_organization_shape) + [matrix_rows, matrix_cols]
                sample_tensor = stacked.reshape(intermediate_shape, order=reshape_order)
                # Move the matrix dimensions (last 2) to the front
                ndim = len(sample_tensor.shape)
                new_axes = list(range(ndim - 2, ndim)) + list(range(ndim - 2))
                sample_tensor = np.transpose(sample_tensor, new_axes)
            else:
                sample_tensor = stacked[0]  # Only one file, just use the matrix
        
        samples.append(sample_tensor)
    
    # Stack all samples into final tensor with sample dimension first.
    return _pad_samples_to_common_shape(samples, pad_value)


def _normalize_data_path(data_path) -> List[str]:
    """
    Normalize data_path to a list of file paths.
    
    Args:
        data_path: Can be a list of paths, a semicolon-separated string, or a single path
        
    Returns:
        List of file path strings
    """
    if data_path is None:
        return []
    
    if isinstance(data_path, str):
        # Could be semicolon-separated or a single path
        if ';' in data_path:
            return [p.strip() for p in data_path.split(';') if p.strip()]
        else:
            return [data_path.strip()] if data_path.strip() else []
    elif isinstance(data_path, list):
        result = []
        for item in data_path:
            if isinstance(item, str):
                result.append(item.strip())
            else:
                result.append(str(item))
        return [p for p in result if p]
    else:
        return [str(data_path)]


def _load_y_data(y_path: str, separator: Optional[str] = None, num_headlines: int = 0, num_header_columns: int = 0) -> np.ndarray:
    """Load Y data as 2D matrix using specified separator, preserving matrix structure."""
    data = _load_file(y_path, separator, num_headlines, num_header_columns)
    # Keep as 2D if multiple columns, otherwise reshape to column vector
    if data.ndim == 1:
        return data.reshape(-1, 1)
    return data


def _drop_leading_nan_header_row(
    Y: Optional[np.ndarray],
    expected_rows: Optional[int],
) -> Tuple[Optional[np.ndarray], bool]:
    """Drop a leading all-NaN row when it likely comes from an unskipped header line."""
    if Y is None:
        return None, False

    try:
        y_arr = np.asarray(Y, dtype=float)
    except Exception:
        return Y, False

    if y_arr.ndim == 1:
        y_arr = y_arr.reshape(-1, 1)
    if y_arr.shape[0] == 0:
        return y_arr, False

    first_row_all_nan = bool(np.isnan(y_arr[0]).all())
    if not first_row_all_nan:
        return y_arr, False

    if expected_rows is None:
        return y_arr, False

    # Only auto-drop when there is exactly one extra row, which strongly indicates
    # a header row was interpreted as data.
    if int(y_arr.shape[0]) == int(expected_rows) + 1:
        return np.asarray(y_arr[1:, :], dtype=float), True

    return y_arr, False


def _load_class_data(cdata_path: str) -> List[Any]:
    """Load classification data, supporting single or multi-layer labels per sample row."""
    rows: List[List[str]] = []
    max_cols = 1

    with open(cdata_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue

            if ',' in stripped:
                values = [token.strip() for token in stripped.split(',') if token.strip()]
            elif '\t' in stripped:
                values = [token.strip() for token in stripped.split('\t') if token.strip()]
            else:
                values = [token.strip() for token in re.split(r'\s+', stripped) if token.strip()]

            if not values:
                continue

            rows.append(values)
            max_cols = max(max_cols, len(values))

    if max_cols <= 1:
        return [row[0] for row in rows]

    normalized_rows: List[List[str]] = []
    for row in rows:
        if len(row) < max_cols:
            normalized_rows.append(row + ["" for _ in range(max_cols - len(row))])
        else:
            normalized_rows.append(row)
    return normalized_rows


def _parse_column_spec(spec: str) -> List[int]:
    """Parse a column specification string into a sorted list of 0-based column indices.

    Supported formats (1-based indexing):
    - Single value:           "3"      → [2]
    - Comma/space separated:  "1,3,5"  → [0, 2, 4]
    - Colon range:            "1:4"    → [0, 1, 2, 3]
    - Dash range:             "1-4"    → [0, 1, 2, 3]
    - Stepped colon range:    "2:2:6"  → [1, 3, 5]  (start:step:end)
    - Mixed:                  "1,3:5"  → [0, 2, 3, 4]
    """
    if not spec or not spec.strip():
        return []

    indices: Set[int] = set()
    tokens = [token.strip() for token in re.split(r'[\s,]+', spec.strip()) if token.strip()]

    for token in tokens:
        try:
            values = parse_numeric_spec(token)
        except Exception:
            continue

        for value in values:
            if isinstance(value, float) and not value.is_integer():
                continue
            idx = int(value)
            if idx >= 1:
                indices.add(idx - 1)

    return sorted(indices)


def _load_file_raw_rows(path: str, separator: Optional[str], num_headlines: int, num_header_columns: int = 0) -> List[List[str]]:
    """Load a file and return every data row as a list of string tokens.

    Headline rows are skipped.  Empty lines are ignored.
    Works for both text files and Excel files.
    """
    rows: List[List[str]] = []

    if path.lower().endswith(('.xlsx', '.xls')):
        df = pd.read_excel(path, header=None, skiprows=num_headlines, dtype=str)
        df = df.fillna('')
        for _, row in df.iterrows():
            tokens = [str(v).strip() for v in row.tolist()]
            # Drop trailing empty tokens
            while tokens and tokens[-1] == '':
                tokens.pop()
            if num_header_columns > 0:
                tokens = tokens[num_header_columns:]
            if tokens:
                rows.append(tokens)
    else:
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            all_lines = f.readlines()

        # Skip headline rows
        data_lines = all_lines[num_headlines:]

        for line in data_lines:
            stripped = line.strip()
            if not stripped:
                continue
            if separator is None:
                tokens = re.split(r'\s+', stripped)
            elif separator == '\t':
                tokens = stripped.split('\t')
            else:
                tokens = stripped.split(separator)
            tokens = [t.strip() for t in tokens]
            if num_header_columns > 0:
                tokens = tokens[num_header_columns:]
            if tokens:
                rows.append(tokens)

    return rows


def _load_x_matrix_with_extraction(
    data_paths: List[str],
    separator: Optional[str],
    num_headlines: int,
    num_header_columns: int,
    transpose: bool,
    y_col_indices: List[int],
    class_col_indices: List[int],
    smp_col_idx: Optional[int] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[List[Any]], Optional[List[str]], List[int]]:
    """Load 1-way X matrix files, extracting Y, class, and/or sample-label columns before numeric conversion.

    Y columns are numeric; class and sample-label columns are kept as raw strings so that
    non-numeric labels survive the process unchanged.  All extracted columns are removed from X.

    Args:
        data_paths:        List of file paths for the X data.
        separator:         Parsed separator character (or None for whitespace).
        num_headlines:     Number of header rows to skip.
        transpose:         Whether to transpose each file's data.
        y_col_indices:     0-based original column indices to use as Y (must be numeric).
        class_col_indices: 0-based original column indices to use as class labels.
        smp_col_idx:       0-based column index whose values become sample labels, or None.

    Returns:
        X:             Processed X matrix (samples × remaining variables).
        Y:             Y matrix (samples × y_cols) or None.
        class_data:    List of class labels (1-D list of strings or 2-D list) or None.
        smp_labels:    List of per-row sample label strings, or None.
        row_counts:    Number of rows contributed by each file.
    """
    remove_set = set(y_col_indices) | set(class_col_indices)
    if smp_col_idx is not None:
        remove_set.add(smp_col_idx)

    X_blocks: List[np.ndarray] = []
    Y_rows: List[List[float]] = []
    class_rows: List[List[str]] = []
    smp_rows: List[str] = []
    row_counts: List[int] = []

    y_only = [c for c in sorted(y_col_indices) if c not in set(class_col_indices)]

    for path in data_paths:
        raw = _load_file_raw_rows(path, separator, num_headlines, num_header_columns)
        if not raw:
            continue

        n_cols = max(len(row) for row in raw)
        x_col_indices = [c for c in range(n_cols) if c not in remove_set]

        x_block: List[List[float]] = []
        for row in raw:
            # --- extract sample label value (single string column) ---
            if smp_col_idx is not None:
                smp_rows.append(row[smp_col_idx] if smp_col_idx < len(row) else '')

            # --- extract class values (strings) ---
            if class_col_indices:
                c_vals = []
                for ci in sorted(class_col_indices):
                    c_vals.append(row[ci] if ci < len(row) else '')
                class_rows.append(c_vals)

            # --- extract numeric X values ---
            x_vals: List[float] = []
            for ci in x_col_indices:
                raw_val = row[ci] if ci < len(row) else ''
                try:
                    x_vals.append(float(raw_val) if raw_val != '' else np.nan)
                except ValueError:
                    x_vals.append(np.nan)
            x_block.append(x_vals)

            # --- extract Y values ---
            if y_only:
                y_vals: List[float] = []
                for ci in y_only:
                    raw_val = row[ci] if ci < len(row) else ''
                    try:
                        y_vals.append(float(raw_val) if raw_val != '' else np.nan)
                    except ValueError:
                        y_vals.append(np.nan)
                Y_rows.append(y_vals)

        X_file = np.array(x_block, dtype=float)
        if transpose:
            X_file = X_file.T
        X_blocks.append(X_file)
        row_counts.append(X_file.shape[0])

    X = np.concatenate(X_blocks, axis=0) if X_blocks else np.empty((0, 0))

    Y: Optional[np.ndarray] = None
    if Y_rows:
        Y = np.array(Y_rows, dtype=float)
        if Y.ndim == 1 or (Y.ndim == 2 and Y.shape[1] == 1):
            Y = Y.reshape(-1, 1)

    class_data: Optional[List[Any]] = None
    if class_rows:
        max_c = max(len(r) for r in class_rows)
        if max_c <= 1:
            class_data = [r[0] if r else '' for r in class_rows]
        else:
            # Pad shorter rows
            class_data = [r + [''] * (max_c - len(r)) for r in class_rows]

    smp_labels_out: Optional[List[str]] = smp_rows if smp_rows else None

    return X, Y, class_data, smp_labels_out, row_counts


def _load_labels(label_path: str) -> List[str]:
    """Load labels from file, one per line."""
    with open(label_path, 'r') as f:
        labels = [line.strip() for line in f if line.strip()]
    return labels


def _generate_sample_labels(data_path: List[str]) -> List[str]:
    """Generate sample labels from filenames without extension."""
    labels = []
    for path in data_path:
        filename = os.path.basename(path)
        name, _ = os.path.splitext(filename)
        labels.append(name)
    return labels


def _generate_row_labels(data_path: List[str], row_counts: List[int]) -> List[str]:
    """Generate sample labels for each row in concatenated matrices."""
    labels = []
    for path, count in zip(data_path, row_counts):
        filename = os.path.basename(path)
        name, _ = os.path.splitext(filename)
        for i in range(1, count + 1):
            labels.append(f"{name}_{i}")
    return labels


def _safe_stat(file_path: str, source_metadata_overrides: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Return basic filesystem metadata for a file path."""
    abs_path = os.path.abspath(file_path)

    if isinstance(source_metadata_overrides, dict):
        override_entry = source_metadata_overrides.get(abs_path)
        if override_entry is None:
            override_entry = source_metadata_overrides.get(abs_path.replace('\\', '/'))
        if isinstance(override_entry, dict):
            return dict(override_entry)

    metadata: Dict[str, Any] = {
        "file_path": abs_path,
        "file_name": os.path.basename(abs_path),
        "file_stem": os.path.splitext(os.path.basename(abs_path))[0],
        "file_extension": os.path.splitext(abs_path)[1]
    }

    try:
        stat_info = os.stat(abs_path)
        metadata["file_size_bytes"] = stat_info.st_size
        metadata["created_time"] = datetime.fromtimestamp(stat_info.st_ctime).isoformat()
        metadata["modified_time"] = datetime.fromtimestamp(stat_info.st_mtime).isoformat()
    except OSError:
        metadata["file_size_bytes"] = None
        metadata["created_time"] = None
        metadata["modified_time"] = None

    return metadata


def _unique_sample_key(metadata: Dict[str, Dict[str, Any]], base_label: str, sample_index: int) -> str:
    """Create a unique dictionary key for metadata entries."""
    key = str(base_label).strip() if str(base_label).strip() else f"sample_{sample_index}"
    if key not in metadata:
        return key

    suffix = 2
    while f"{key}__{suffix}" in metadata:
        suffix += 1
    return f"{key}__{suffix}"


def _build_sample_metadata(smp_labels: List[str], data_paths: List[str], row_counts: List[int],
                           nway_flag: int, data_type: str, multi_file_per_sample: bool,
                           sample_paths: Optional[List[List[str]]] = None,
                           source_metadata_overrides: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Dict[str, Any]]:
    """Build per-sample metadata dictionary extracted from source file metadata."""
    metadata: Dict[str, Dict[str, Any]] = {}

    if multi_file_per_sample and sample_paths:
        for sample_index, sample_label in enumerate(smp_labels):
            files_for_sample = sample_paths[sample_index] if sample_index < len(sample_paths) else []
            sample_index_1b = sample_index + 1
            key = _unique_sample_key(metadata, sample_label, sample_index_1b)
            metadata[key] = {
                "sample_index": sample_index_1b,
                "sample_label": sample_label,
                "source_mode": "multi_file_per_sample",
                "source_files": [_safe_stat(path, source_metadata_overrides) for path in files_for_sample]
            }
        return metadata

    if nway_flag == 1 and data_type == "x_matrix" and row_counts:
        running_index = 0
        for path, count in zip(data_paths, row_counts):
            file_meta = _safe_stat(path, source_metadata_overrides)
            for row_index in range(count):
                if running_index >= len(smp_labels):
                    break
                sample_label = smp_labels[running_index]
                sample_index_1b = running_index + 1
                key = _unique_sample_key(metadata, sample_label, sample_index_1b)
                metadata[key] = {
                    "sample_index": sample_index_1b,
                    "sample_label": sample_label,
                    "source_mode": "matrix_row",
                    "source_file": file_meta,
                    "row_index_in_file": row_index
                }
                running_index += 1

        while running_index < len(smp_labels):
            sample_label = smp_labels[running_index]
            sample_index_1b = running_index + 1
            key = _unique_sample_key(metadata, sample_label, sample_index_1b)
            metadata[key] = {
                "sample_index": sample_index_1b,
                "sample_label": sample_label,
                "source_mode": "unknown"
            }
            running_index += 1
        return metadata

    for sample_index, sample_label in enumerate(smp_labels):
        sample_path = data_paths[sample_index] if sample_index < len(data_paths) else None
        sample_index_1b = sample_index + 1
        key = _unique_sample_key(metadata, sample_label, sample_index_1b)
        metadata[key] = {
            "sample_index": sample_index_1b,
            "sample_label": sample_label,
            "source_mode": "single_file" if sample_path else "unknown",
            "source_file": _safe_stat(sample_path, source_metadata_overrides) if sample_path else None
        }

    return metadata


def _generate_default_axis_info(X: np.ndarray) -> List[np.ndarray]:
    """
    Generate default axis vectors (1 to dimension size) for each axis.
    
    Args:
        X: Data array to match dimensions
        
    Returns:
        List of numpy arrays with values from 1 to dimension size for each axis
    """
    # Generate axis vectors from 1 to dimension size for ALL dimensions (including samples)
    axis_vectors = []
    for dim_size in X.shape:
        axis_vector = np.arange(1, dim_size + 1, dtype=float)
        axis_vectors.append(axis_vector)
    
    return axis_vectors


def _generate_axis_info(axis_info, X: np.ndarray, scale_type: Optional[List[str]] = None) -> Optional[List[np.ndarray]]:
    """
    Generate axis vectors from axis information with optional scale types.
    
    Args:
        axis_info: Axis ranges or semicolon-separated string; empty entries use default indices;
            each range is 'start end', 'start-end', or 'start:end' (supports scientific notation and negative values)
        X: Data array to match dimensions
        scale_type: Optional list of scale types ('Linear', 'Log10', 'Log2', 'Ln') for each dimension
        
    Returns:
        List of numpy arrays representing axis vectors, or None if parsing fails
    """
    if not axis_info:
        return None
    
    try:
        # Normalize axis_info to list
        if isinstance(axis_info, str):
            axis_specs = [spec.strip() for spec in axis_info.split(';')]
        elif isinstance(axis_info, list):
            axis_specs = [spec.strip() if isinstance(spec, str) else spec for spec in axis_info]
        else:
            return None
        
        if not any(axis_specs):
            return None
        
        # Get data shape (excluding sample dimension)
        data_shape = X.shape[1:]  # Skip first dimension (samples)
        
        # Missing trailing specifications use the same defaults as empty entries.
        if len(axis_specs) < len(data_shape):
            axis_specs.extend([""] * (len(data_shape) - len(axis_specs)))
        if len(axis_specs) > len(data_shape):
            print(f"Warning: Number of axis specifications ({len(axis_specs)}) doesn't match data dimensions ({len(data_shape)})")
            return None
        
        # Generate axis vectors
        axis_vectors = []
        
        # First vector: sample indices (auto-generated)
        sample_vector = np.arange(1, X.shape[0] + 1, dtype=float)
        axis_vectors.append(sample_vector)
        
        # Remaining vectors: from axis_info specifications
        for i, (spec, dim_size) in enumerate(zip(axis_specs, data_shape)):
            if not spec:
                axis_vectors.append(np.arange(1, dim_size + 1, dtype=float))
                continue
            
            start = None
            end = None
            
            # Try different separator strategies
            if ' ' in spec:
                parts = spec.split()
                if len(parts) == 2:
                    try:
                        start = float(parts[0])
                        end = float(parts[1])
                    except ValueError:
                        pass
            
            # If space separator didn't work, try dash or colon
            if start is None or end is None:
                # Try to intelligently split on '-' or ':'
                # For '-': find a split point that leaves two valid floats
                # For ':': simpler, just split on the last ':'
                
                if ':' in spec and start is None:
                    # Try colon split (simple case)
                    parts = spec.split(':')
                    if len(parts) == 2:
                        try:
                            start = float(parts[0].strip())
                            end = float(parts[1].strip())
                        except ValueError:
                            pass
                
                if start is None and '-' in spec:
                    # Try dash split (more complex due to scientific notation and negative numbers)
                    # Strategy: try to find a split point that makes both sides valid floats
                    # Look for '-' that's not part of scientific notation (not preceded by e/E)
                    # and not at the start of a negative number (not right after another separator)
                    
                    for split_idx in range(1, len(spec)):
                        if spec[split_idx] == '-':
                            left = spec[:split_idx].strip()
                            right = spec[split_idx+1:].strip()
                            if left and right:
                                try:
                                    start_val = float(left)
                                    end_val = float(right)
                                    start = start_val
                                    end = end_val
                                    break
                                except ValueError:
                                    continue
            
            if start is None or end is None:
                print(f"Warning: Invalid axis specification '{spec}'. Expected format: 'start end' (space, '-', or ':' separated)")
                return None
            
            try:
                
                # Get scale type for this dimension (default to Linear)
                current_scale = 'Linear'
                if scale_type and i < len(scale_type) and scale_type[i]:
                    current_scale = scale_type[i]
                
                axis_vector = _generate_scaled_vector(start, end, dim_size, current_scale)
                axis_vectors.append(axis_vector)
            except ValueError:
                print(f"Warning: Could not parse axis values from '{spec}'")
                return None
        
        return axis_vectors
    
    except Exception as e:
        print(f"Error generating axis information: {e}")
        return None


def _generate_scaled_vector(start: float, end: float, num_points: int, scale_type: str) -> np.ndarray:
    """
    Generate a vector from start to end with the specified scale type.
    
    Args:
        start: Start value
        end: End value
        num_points: Number of points in the vector
        scale_type: Scale type ('Linear', 'Log10', 'Log2', 'Ln')
        
    Returns:
        Numpy array with scaled values
    """
    if scale_type == 'Linear' or not scale_type:
        return np.linspace(start, end, num_points)
    elif scale_type == 'Log10':
        # Generate logarithmically spaced values (base 10)
        if start <= 0 or end <= 0:
            print(f"Warning: Log10 scale requires positive values. Using linear scale instead.")
            return np.linspace(start, end, num_points)
        return np.logspace(np.log10(start), np.log10(end), num_points)
    elif scale_type == 'Log2':
        # Generate logarithmically spaced values (base 2)
        if start <= 0 or end <= 0:
            print(f"Warning: Log2 scale requires positive values. Using linear scale instead.")
            return np.linspace(start, end, num_points)
        return np.logspace(np.log2(start), np.log2(end), num_points, base=2)
    elif scale_type == 'Ln':
        # Generate logarithmically spaced values (natural log)
        if start <= 0 or end <= 0:
            print(f"Warning: Ln scale requires positive values. Using linear scale instead.")
            return np.linspace(start, end, num_points)
        return np.logspace(np.log(start), np.log(end), num_points, base=np.e)
    else:
        print(f"Warning: Unknown scale type '{scale_type}'. Using linear scale.")
        return np.linspace(start, end, num_points)


def _load_axis_text_info(
    var_path: Optional[List[str]],
    smp_labels: List[str],
    nway_flag: int,
    axis_n_info: Optional[List[np.ndarray]],
    prefer_axis_numeric_labels: Optional[List[bool]] = None,
) -> List[List[str]]:
    """
    Load axis text labels from files and build axis_t_info structure.
    
    Args:
        var_path: List of file paths for axis labels (one per dimension)
        smp_labels: Sample labels (used for position 0)
        nway_flag: Number of dimensions (excluding samples)
        axis_n_info: Axis numerical vectors (used for fallback label generation)
        prefer_axis_numeric_labels: Per-dimension flags for generating missing text
                       labels from axis_n_info values when available.
        
    Returns:
        List of string lists, where position 0 is sample labels and subsequent positions
        are from loaded files, or fallback "V1, V2, ..." labels if not provided
    """
    # Initialize axis_t_info with sample labels as first element
    axis_t_info = [smp_labels.copy() if smp_labels else []]
    
    # Initialize remaining positions with empty lists (will be filled or get fallback)
    for i in range(nway_flag):
        axis_t_info.append([])
    
    def _resolve_expected_axis_length(axis_slot: int) -> Optional[int]:
        if axis_n_info is None or axis_slot >= len(axis_n_info):
            return None
        axis_entry = axis_n_info[axis_slot]
        if axis_entry is None:
            return None
        try:
            return int(np.asarray(axis_entry).reshape(-1).size)
        except Exception:
            return None

    mismatch_warning_message = "Axis file size does not match the loaded data dimension. Falling back to generic index axis."

    def _fallback_to_generic_axis(axis_slot: int, expected_len: Optional[int], path: str, current_len: int) -> None:
        if axis_n_info is not None and axis_slot < len(axis_n_info) and expected_len is not None and expected_len > 0:
            axis_n_info[axis_slot] = np.arange(1, expected_len + 1, dtype=float)
        axis_t_info[axis_slot] = []
        print(
            f"Warning: Axis file '{path}' has {current_len} values but expected {expected_len}. "
            f"Falling back to generic index axis."
        )
        emit_execution_warning(
            code="axis_file_mismatch_fallback",
            text=mismatch_warning_message,
            details={
                "axis_file_path": path,
                "expected_length": expected_len,
                "actual_length": current_len,
                "axis_slot": axis_slot,
            },
        )

    # If var_path is provided, load files
    if var_path:
        for i, path in enumerate(var_path):
            if i >= nway_flag:
                break  # Don't exceed nway_flag dimensions
            
            if path and path.strip():
                try:
                    # Try to load the file content
                    file_content = _load_axis_file_content(path)
                    
                    if file_content is not None and len(file_content) > 0:
                        axis_slot = i + 1
                        expected_len = _resolve_expected_axis_length(axis_slot)
                        current_len = len(file_content)
                        if expected_len is not None and expected_len > 0 and current_len != expected_len:
                            _fallback_to_generic_axis(axis_slot, expected_len, path, current_len)
                            continue
                        is_numeric, values = _check_if_numeric(file_content)
                        
                        if is_numeric and axis_n_info is not None:
                            # Override the corresponding axis_n_info vector
                            # Position in axis_n_info is i+1 (0 is samples)
                            if axis_slot < len(axis_n_info):
                                axis_n_info[i + 1] = values
                        
                        # Always store as text labels (numeric values become strings)
                        axis_t_info[axis_slot] = file_content
                except Exception as e:
                    print(f"Warning: Could not load axis labels from '{path}': {e}")
                    axis_t_info[i + 1] = []
    
    # Generate fallback labels for any dimension that has empty list
    for i in range(1, len(axis_t_info)):
        if not axis_t_info[i]:  # Empty list
            # Determine size from axis_n_info if available
            dim_size = 0
            axis_vector = None
            if axis_n_info is not None and i < len(axis_n_info) and axis_n_info[i] is not None:
                axis_vector = np.asarray(axis_n_info[i]).reshape(-1)
                dim_size = len(axis_vector)

            if (prefer_axis_numeric_labels and i - 1 < len(prefer_axis_numeric_labels)
                    and prefer_axis_numeric_labels[i - 1] and axis_vector is not None and dim_size > 0):
                # Mirror generated numeric axis vectors into text labels.
                axis_t_info[i] = [f"{float(v):g}" for v in axis_vector]
                continue
            
            if dim_size > 0:
                # Generate V1, V2, V3, ... labels
                axis_t_info[i] = [f"V{j + 1}" for j in range(dim_size)]
    
    return axis_t_info


def _load_axis_file_content(path: str) -> Optional[List[str]]:
    """
    Load content from an axis labels file.
    
    Args:
        path: Path to the file
        
    Returns:
        List of axis tokens (row-wise or column-wise) or None if loading fails.
        Separator is auto-detected per file (comma, tab, semicolon, or whitespace).
    """
    try:
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            raw_lines = [line.strip() for line in f if line.strip()]

        if not raw_lines:
            return []

        first_line = raw_lines[0]
        if ',' in first_line:
            delimiter = ','
        elif '\t' in first_line:
            delimiter = '\t'
        elif ';' in first_line:
            delimiter = ';'
        else:
            delimiter = None  # whitespace-delimited

        content: List[str] = []
        for line in raw_lines:
            # Accept vectors written either as:
            # - one value per line (column vector), or
            # - many values in one line (row vector), using one delimiter per file.
            if delimiter is None:
                tokens = [token for token in re.split(r"\s+", line) if token]
            else:
                tokens = [token.strip() for token in line.split(delimiter) if token.strip()]
            if tokens:
                content.extend(tokens)
        return content
    except Exception as e:
        print(f"Error loading axis file '{path}': {e}")
        return None


def _check_if_numeric(content: List[str]) -> Tuple[bool, Optional[np.ndarray]]:
    """
    Check if file content is numerical and convert to numpy array if so.
    
    Args:
        content: List of strings from file
        
    Returns:
        Tuple of (is_numeric, numpy_array or None)
    """
    try:
        values = []
        for item in content:
            # Try to parse as float
            val = float(item)
            values.append(val)
        return True, np.array(values, dtype=float)
    except (ValueError, TypeError):
        return False, None


def _resolve_translation_term(translation_keys: Optional[Dict[str, Any]], key: str, default: str) -> str:
    """Resolve a localized term from function config translation keys."""
    if not isinstance(translation_keys, dict):
        return default
    value = translation_keys.get(key)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return default


def _generate_dim_labels(dim_labels, nway_flag: int, translation_keys: Optional[Dict[str, Any]] = None) -> List[str]:
    """
    Generate dimension labels from user input.
    
    Args:
        dim_labels: List of dimension names or comma-separated string (e.g., "wavelength,time")
        nway_flag: Number of dimensions (excluding samples)
        translation_keys: Optional dict of localized term overrides from the function config
        
    Returns:
        List of dimension labels starting with "Samples" followed by user-provided names
        or default W-prefixed names for empty values (e.g., W1, W2); for first-order data
        (nway_flag == 1) the single non-sample direction defaults to "Variable".
    """
    # Start with "Samples" as the first label
    result = ["Samples"]
    
    # Normalize dim_labels to list (handle both string and list inputs)
    user_labels = []
    if dim_labels:
        if isinstance(dim_labels, str):
            # Parse from comma-separated string
            user_labels = [label.strip() for label in dim_labels.split(',') if label.strip()]
        elif isinstance(dim_labels, list):
            user_labels = [label.strip() if isinstance(label, str) else label for label in dim_labels]
    
    # Resolve translatable default terms
    default_variable_label = _resolve_translation_term(translation_keys, "variable", "Variable")
    default_way_prefix = _resolve_translation_term(translation_keys, "way_prefix", "W")

    # Build labels for each dimension
    for i in range(nway_flag):
        if i < len(user_labels) and user_labels[i]:
            # Use user-provided label
            result.append(user_labels[i])
        elif nway_flag == 1:
            # First-order data: single non-sample direction uses "Variable"
            result.append(default_variable_label)
        else:
            # Multiway data: use W-prefixed default name (1-based)
            result.append(f"{default_way_prefix}{i + 1}")
    
    return result
