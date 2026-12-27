"""Additional checks on copies of frozen wrappers. See README.md for derivations."""
import re

# Extra results beyond the comparisons already made by the old wrapper.
EXTRA = {
    "21": ("reference_buf", {"output_buf2": 9}),
    "22": ("reference_buf", {"output_buf0": 1, "output_buf1": 1, "output_buf2": 3, "output_buf3": 8}),
    "23": ("reference_buf1", {"output_buf0": 1, "output_buf2": 2, "output_buf3": 3}),
    "24": ("reference_buf1", {"output_buf0": 1, "output_buf2": 2, "output_buf3": 3}),
    "53": ("reference_buf0", {"output_buf1": 5}),
}

# Fully overwritten outputs only. Match a second call to its own reference.
OUTPUTS = {
    "55": (("output_buf0", "reference_buf0"),),
    **dict.fromkeys(("56", "58", "59"), (("tiramisu_output", "reference_output"),)),
    **dict.fromkeys(("77", "78"), (("output_buf", "reference_buf"),)),
    **dict.fromkeys(("76", "79", "84", "142", "143", "153", "154"), (("output", "reference"),)),
    "85": (("O1", "R1"), ("O2", "R2")),
    "155": (("C", "C_ref"),),
}
INITIALIZED = {"55", "142", "143", "153", "154", "155"}
INTERIORS = {
    "191": """
    Halide::Buffer<uint8_t> expected(SIZE1, SIZE1);
    expected.fill(2);
    for (int i = 1; i < SIZE1 - 2; ++i)
        for (int j = 1; j < SIZE1 - 2; ++j)
            expected(j, i) = static_cast<uint8_t>(expected(j, i-1) + expected(j, i+1) +
                expected(j-1, i) + expected(j+1, i) + expected(3, i));
    for (int i = 1; i < SIZE1 - 2; ++i)
        for (int j = 1; j < SIZE1 - 2; ++j)
            expected(j, i) = static_cast<uint8_t>(expected(j, i) + 5);
    compare_buffers("test_191", output_buf0, expected);
""",
    "196": """
    for (int i = 0; i < NN; ++i)
        for (int j = 0; j < MM; ++j)
            reference_buf(j, i) = i >= 1 && j >= 3 ? 7 : 13;
    compare_buffers("test_196", output_buf, reference_buf);
""",
}
RECHECK = set(EXTRA) | set(OUTPUTS) | set(INTERIORS)
CHECKED = re.compile(r"checked_aot\([^;]*\);")


def comparisons(row):
    key = row["id"]
    extra = len(EXTRA[key][1]) if key in EXTRA else int(key in INTERIORS)
    return row["comparisons"] + extra


def strengthen(row, wrapper):
    key = row["id"]
    if key in OUTPUTS:
        pairs = iter(OUTPUTS[key])

        def prepare(match):
            output, reference = next(pairs)
            if output + ".raw_buffer()" not in match[0]:
                raise ValueError(f"unexpected output for {key}")
            keep = "true" if key in INITIALIZED else "false"
            return f"prepare_output({output}, {reference}, {keep});\n    " + match[0]

        wrapper, count = CHECKED.subn(prepare, wrapper)
        if count != len(OUTPUTS[key]):
            raise ValueError(f"unexpected output count for {key}")
    checks = INTERIORS.get(key, "")
    if key in EXTRA:
        reference, outputs = EXTRA[key]
        for name, value in outputs.items():
            checks += (f"    {reference}.fill({value});\n"
                       f'    compare_buffers("test_{key}_{name}", {name}, {reference});\n')
    if checks:
        if wrapper.count("return 0;") != 1:
            raise ValueError(f"unexpected wrapper exit for {key}")
        wrapper = wrapper.replace("return 0;", checks + "    return 0;")
    if len(re.findall(r"\bcompare_buffers\s*\(", wrapper)) != comparisons(row):
        raise ValueError(f"unexpected comparisons for {key}")
    return wrapper


def host_test(key, wrapper):
    """After a genuine host AOT call, optionally restore one pre-call element.

    Only the extra host test has the injection code. The original host driver
    and all RV64 applications retain their normal interface.
    """
    if key in EXTRA:
        faults = {name: f"{name}.data()[0]" for name in EXTRA[key][1]}
    elif key in OUTPUTS:
        faults = {name: f"{name}.data()[0]" for name, _ in OUTPUTS[key]}
    elif key == "191":
        faults = {"output_buf0": "output_buf0(1, 1)"}
    elif key == "196":
        faults = {"output_buf": "output_buf(3, 8)"}
    else:
        raise ValueError(f"no write test for {key}")

    def inject(match):
        before, after = [], []
        for name, cell in faults.items():
            if name + ".raw_buffer()" not in match[0]:
                continue
            before.append(f"const auto saved_{name} = {cell};")
            after.append(f'if (argc == 2 && std::string(argv[1]) == "{name}") {cell} = saved_{name};')
        return "\n    ".join([*before, match[0], *after])

    driver = CHECKED.sub(inject, wrapper.replace("int main(int, char **)", "int main(int argc, char **argv)"))
    if driver.count("const auto saved_") != len(faults) or "int argc" not in driver:
        raise ValueError(f"cannot inject missing writes for {key}")
    return driver, list(faults)
