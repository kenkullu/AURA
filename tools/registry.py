from datetime import datetime
import ast
import operator
import platform
import psutil


def get_current_time():
    return datetime.now().strftime("%I:%M:%S %p")


def get_system_info():
    return {
        "system": platform.system(),
        "release": platform.release(),
        "processor": platform.processor(),
        "cpu_percent": psutil.cpu_percent(interval=0.5),
        "ram_total_gb": round(
            psutil.virtual_memory().total / (1024 ** 3), 2
        ),
        "ram_used_percent": psutil.virtual_memory().percent
    }


ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def calculate(expression: str):
    if len(expression) > 100:
        raise ValueError("Expression is too long.")

    tree = ast.parse(expression, mode="eval")

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)

        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value

        if isinstance(node, ast.BinOp):
            operation = ALLOWED_OPERATORS.get(type(node.op))

            if operation is None:
                raise ValueError("Operator not allowed.")

            left = evaluate(node.left)
            right = evaluate(node.right)

            if isinstance(node.op, ast.Pow) and abs(right) > 10:
                raise ValueError("Exponent is too large.")

            result = operation(left, right)

            if abs(result) > 1e100:
                raise ValueError("Result is too large.")

            return result

        if isinstance(node, ast.UnaryOp):
            operation = ALLOWED_OPERATORS.get(type(node.op))

            if operation is None:
                raise ValueError("Operator not allowed.")

            return operation(evaluate(node.operand))

        raise ValueError("Invalid mathematical expression.")

    return evaluate(tree)


TOOLS = {
    "get_current_time": get_current_time,
    "get_system_info": get_system_info,
    "calculate": calculate,
}


def execute_tool(name: str, arguments: dict):
    if name not in TOOLS:
        raise ValueError(f"Tool not allowed: {name}")

    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a dictionary.")

    if name in ("get_current_time", "get_system_info"):
        if arguments:
            raise ValueError("This tool does not accept arguments.")

    elif name == "calculate":
        if set(arguments) != {"expression"}:
            raise ValueError("Calculator requires only an expression.")

        if not isinstance(arguments["expression"], str):
            raise ValueError("Expression must be text.")

    return TOOLS[name](**arguments)