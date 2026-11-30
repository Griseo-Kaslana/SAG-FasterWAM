"""Adapt the pinned RoboTwin entrypoint without editing its source files."""

from __future__ import annotations

import ast
import inspect
import textwrap


def run_official_main(module, config: dict, episode_count: int):
    """Use the requested count for both the upstream loop and its result file.

    RoboTwin's pinned main() assigns a literal 100 to test_num, ignoring
    eval_num_episodes. Replace only that assignment in an in-memory copy of
    main(). Keep its model/environment setup and output handling unchanged.
    """
    if type(episode_count) is not int or episode_count <= 0:
        raise ValueError("episode_count must be a positive integer")
    main = module.main
    source, first_line = inspect.getsourcelines(main)
    tree = ast.parse(textwrap.dedent("".join(source)))
    function = tree.body[0]
    assignments = [
        node for node in function.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "test_num"
                for target in node.targets)
    ]
    if (len(assignments) != 1 or not isinstance(assignments[0].value, ast.Constant)
            or assignments[0].value.value != 100):
        raise RuntimeError("Unexpected RoboTwin main(): expected one test_num = 100 assignment")
    assignments[0].value = ast.copy_location(ast.Constant(episode_count), assignments[0].value)
    ast.fix_missing_locations(tree)
    ast.increment_lineno(tree, first_line - 1)
    namespace = {**main.__globals__, **inspect.getclosurevars(main).nonlocals}
    exec(compile(tree, inspect.getfile(main), "exec"), namespace)
    return namespace[main.__name__]({**config, "eval_num_episodes": episode_count})
