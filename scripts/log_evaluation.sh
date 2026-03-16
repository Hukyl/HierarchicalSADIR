
#!/bin/bash

# Display usage if help is requested
if [[ "$1" == "-h" ]] || [[ "$1" == "--help" ]] || [[ -z "$1" ]]; then
    echo "Usage: $0 SCRIPT_NAME [COMMAND] [LOG_PREFIX] [OUTPUT_BASE] [-- PYTHON_ARGS...]"
    echo ""
    echo "Arguments:"
    echo "  SCRIPT_NAME    Python script to run (required)"
    echo "  COMMAND        Command to run (for command.py: evaluate or hyperparameter_search)"
    echo "  LOG_PREFIX     Prefix for log filename (auto-deduced from script/command name if not provided)"
    echo "  OUTPUT_BASE    Base directory for logs (default: evaluation_results)"
    echo "  --             Optional separator: everything after this is passed to Python script"
    echo "  PYTHON_ARGS    Additional arguments to pass to Python script (e.g., --n-jobs 4)"
    echo ""
    echo "Examples:"
    echo "  $0 command.py evaluate                    # Log prefix: evaluate"
    echo "  $0 command.py hyperparameter_search      # Log prefix: hyperparameter_search"
    echo "  $0 run_hyperparameter_search.py          # Log prefix auto-deduced: hyperparameter_search"
    echo "  $0 my_script.py                          # Log prefix auto-deduced: my_script"
    echo "  $0 command.py evaluate my_log             # Custom log prefix"
    echo "  $0 command.py evaluate my_log results     # All custom"
    echo "  $0 command.py evaluate -- --n-jobs 4     # Pass --n-jobs to Python script"
    echo "  $0 command.py evaluate my_log -- --n-jobs 4  # Custom prefix + Python args"
    exit 0
fi

# Required argument
SCRIPT_NAME="$1"

# Find where Python arguments start (either explicit -- separator or first -- argument)
PYTHON_ARGS_START=0
for i in $(seq 2 $#); do
    if [[ "${!i}" == "--" ]]; then
        # Explicit separator found, everything after goes to Python
        PYTHON_ARGS_START=$((i + 1))
        break
    elif [[ "${!i}" == "--"* ]]; then
        # First -- argument found, this and everything after goes to Python
        PYTHON_ARGS_START=$i
        break
    fi
done

# Extract positional arguments (before Python args)
# Only extract up to PYTHON_ARGS_START (or all if no Python args)
COMMAND=""
LOG_PREFIX_ARG=""
OUTPUT_BASE_ARG=""

if [[ $PYTHON_ARGS_START -eq 0 ]]; then
    # No Python args found, use all remaining args as positional
    COMMAND="$2"
    LOG_PREFIX_ARG="$3"
    OUTPUT_BASE_ARG="$4"
else
    # Python args start at position PYTHON_ARGS_START
    # Extract positional args only before that point
    if [[ $PYTHON_ARGS_START -gt 2 ]]; then
        COMMAND="$2"
    fi
    if [[ $PYTHON_ARGS_START -gt 3 ]]; then
        LOG_PREFIX_ARG="$3"
    fi
    if [[ $PYTHON_ARGS_START -gt 4 ]]; then
        OUTPUT_BASE_ARG="$4"
    fi
fi

# Collect Python arguments
PYTHON_ARGS=("$SCRIPT_NAME")
if [[ $PYTHON_ARGS_START -gt 0 ]]; then
    # Skip the -- separator if present
    START_IDX=$PYTHON_ARGS_START
    if [[ "${!START_IDX}" == "--" ]]; then
        START_IDX=$((START_IDX + 1))
    fi
    for i in $(seq $START_IDX $#); do
        PYTHON_ARGS+=("${!i}")
    done
fi

# Check if this is command.py with a command argument
SCRIPT_BASENAME=$(basename "$SCRIPT_NAME")
if [[ "$SCRIPT_BASENAME" == "command.py" ]] && [[ -n "$COMMAND" ]] && [[ "$COMMAND" != "--"* ]]; then
    # This is command.py with a command, use the command as log prefix
    if [[ -z "$LOG_PREFIX_ARG" ]]; then
        LOG_PREFIX="$COMMAND"
    else
        LOG_PREFIX="$LOG_PREFIX_ARG"
    fi
    OUTPUT_BASE="${OUTPUT_BASE_ARG:-evaluation_results}"
    # Add command to Python args if not already there
    if [[ ${#PYTHON_ARGS[@]} -eq 1 ]] || [[ "${PYTHON_ARGS[1]}" != "$COMMAND" ]]; then
        # Insert COMMAND after SCRIPT_NAME
        PYTHON_ARGS=("${PYTHON_ARGS[0]}" "$COMMAND" "${PYTHON_ARGS[@]:1}")
    fi
else
    # Traditional script execution
    if [[ -z "$COMMAND" ]] || [[ "$COMMAND" == "--"* ]]; then
        # Get basename (remove directory path)
        SCRIPT_BASENAME=$(basename "$SCRIPT_NAME")
        # Remove .py extension
        SCRIPT_BASENAME="${SCRIPT_BASENAME%.py}"
        # Remove common prefixes (run_, execute_, etc.)
        DEDUCED_PREFIX="${SCRIPT_BASENAME#run_}"
        DEDUCED_PREFIX="${DEDUCED_PREFIX#execute_}"
        DEDUCED_PREFIX="${DEDUCED_PREFIX#run}"
        # Use deduced prefix or fallback to script basename
        LOG_PREFIX="${DEDUCED_PREFIX:-$SCRIPT_BASENAME}"
        OUTPUT_BASE="${LOG_PREFIX_ARG:-evaluation_results}"
    else
        LOG_PREFIX="$COMMAND"
        OUTPUT_BASE="${LOG_PREFIX_ARG:-evaluation_results}"
    fi
    # Python args already set to just script name, additional args added above
fi

# Create output directory based on current date if it doesn't exist
OUTPUT_DIR="${OUTPUT_BASE}/$(date +%Y-%m-%d)"
mkdir -p "$OUTPUT_DIR"

# Generate log filename with timestamp
LOG_FILE="${OUTPUT_DIR}/${LOG_PREFIX}_$(date +%H%M%S).log"

# Check if script exists
if [[ ! -f "$SCRIPT_NAME" ]]; then
    echo "Error: Script '$SCRIPT_NAME' not found!" >&2
    exit 1
fi

# Run the script and log to date-based directory
echo "Running: python ${PYTHON_ARGS[*]}"
echo "Logging to: $LOG_FILE"
python "${PYTHON_ARGS[@]}" 2>&1 | tee "$LOG_FILE"