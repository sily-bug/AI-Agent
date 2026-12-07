from schemas.tool import CalculatorArgs


async def calculator(args: CalculatorArgs) -> dict:
    a, b = args.a, args.b

    if args.operation == "add":
        result = a + b
    elif args.operation == "subtract":
        result = a - b
    elif args.operation == "multiply":
        result = a * b
    else:
        if b == 0:
            raise ZeroDivisionError("除数不能为零")
        result = a / b

    return {"result": result}