#!/bin/bash

# Comprehensive test runner for the RL task

echo "=================================================="
echo "RL TASK - COMPREHENSIVE TEST SUITE"
echo "=================================================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Track results
TESTS_PASSED=0
TESTS_FAILED=0

# Function to run a test
run_test() {
    local test_name=$1
    local test_command=$2
    
    echo ""
    echo "Running: $test_name"
    echo "--------------------------------------------------"
    
    if eval $test_command; then
        echo -e "${GREEN}✓ $test_name PASSED${NC}"
        ((TESTS_PASSED++))
        return 0
    else
        echo -e "${RED}✗ $test_name FAILED${NC}"
        ((TESTS_FAILED++))
        return 1
    fi
}

# Ensure we're in the right directory
cd "$(dirname "$0")"

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo -e "${YELLOW}Virtual environment not found. Running setup...${NC}"
    bash setup.sh
fi

# Activate virtual environment
source venv/bin/activate

echo ""
echo "Environment: $(python --version)"
echo ""

# Run tests
run_test "Basic Task Test" "python test_task.py"
run_test "Comprehensive Unit Tests" "python test_suite.py"
run_test "Integration Tests" "python test_integration.py"

# Additional quick checks
echo ""
echo "--------------------------------------------------"
echo "Running Quick Validation Checks..."
echo "--------------------------------------------------"

# Check file existence
echo "Checking required files..."
required_files=(
    "task_prompt.md"
    "task.py"
    "solution.py"
    "test_task.py"
    "test_suite.py"
    "test_integration.py"
    "README.md"
    "START_HERE.md"
)

all_files_exist=true
for file in "${required_files[@]}"; do
    if [ -f "$file" ]; then
        echo "  ✓ $file"
    else
        echo "  ✗ $file (missing)"
        all_files_exist=false
    fi
done

if [ "$all_files_exist" = true ]; then
    echo -e "${GREEN}✓ All required files present${NC}"
    ((TESTS_PASSED++))
else
    echo -e "${RED}✗ Some required files missing${NC}"
    ((TESTS_FAILED++))
fi

# Check line count
echo ""
echo "Checking code line count..."
total_lines=$(wc -l task_prompt.md task.py solution.py | tail -1 | awk '{print $1}')
echo "  Total lines: $total_lines"

if [ "$total_lines" -lt 300 ]; then
    echo -e "${GREEN}✓ Under 300 line requirement ($total_lines lines)${NC}"
    ((TESTS_PASSED++))
else
    echo -e "${YELLOW}⚠ Over 300 lines ($total_lines lines)${NC}"
fi

# Print summary
echo ""
echo "=================================================="
echo "TEST SUMMARY"
echo "=================================================="
echo "Tests Passed: $TESTS_PASSED"
echo "Tests Failed: $TESTS_FAILED"
echo ""

if [ $TESTS_FAILED -eq 0 ]; then
    echo -e "${GREEN}✓✓✓ ALL TESTS PASSED! ✓✓✓${NC}"
    echo ""
    echo "Your RL task is ready for submission!"
    exit 0
else
    echo -e "${RED}✗✗✗ SOME TESTS FAILED ✗✗✗${NC}"
    echo ""
    echo "Please review the failed tests above."
    exit 1
fi

