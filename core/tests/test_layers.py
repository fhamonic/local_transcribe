"""How the modules of local_transcribe depend on one another, read from the source of the package the tests import: no
import cycle but those allowed, a list that may only shrink; and every name a test patches on a module is defined in
that module and imported by name nowhere, or is one that a package's facade re-exports in its __all__ and that no other
module reads where it is defined, so that the patch reaches every caller. A patch that stops applying when code moves
fails here, instead of leaving its test to pass without it."""
import ast
import itertools
from pathlib import Path

import local_transcribe

PACKAGE = Path(local_transcribe.__file__).parent
PKG = "local_transcribe"
TESTS = Path(__file__).parent

# The imports allowed to close a cycle. An entry whose import is gone, or closes no cycle any more, fails the test until
# it is taken out: the list may only shrink.
CYCLES_ALLOWED: set[tuple[str, str]] = set()  # (importer, imported)
# Modules a test may patch on the module that imports them
PATCHED_IMPORTS = {"sys", "time"}


def sources() -> dict[str, ast.Module]:
    """Every module of the package, by its name below local_transcribe ("cli", "pipeline", "pipeline.render"; ""
    for the package's own __init__.py), parsed."""
    found = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        parts = path.relative_to(PACKAGE).with_suffix("").parts
        found[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = ast.parse(
            path.read_text(encoding="utf-8"), filename=str(path))
    return found


def is_package(name: str, modules) -> bool:
    return name == "" or any(m.startswith(name + ".") for m in modules)


def below(module: str, name: str) -> str:
    return f"{module}.{name}" if module else name


def imported(node: ast.AST, module: str, modules) -> list[tuple[str, str, str | None]]:
    """What the import statement `node` in `module` binds, for the modules of the package only: (the name bound, the
    module read, the name taken from it or None when the module itself is bound)."""
    if isinstance(node, ast.Import):
        return [(a.asname, a.name[len(PKG) + 1:], None) if a.asname else (PKG, "", None) for a in node.names
                if a.name == PKG or a.name.startswith(PKG + ".")]
    if not isinstance(node, ast.ImportFrom):
        return []
    if node.level:
        base = module.split(".") if is_package(module, modules) else module.split(".")[:-1]
        source = ".".join(base[:len(base) - node.level + 1] + ([node.module] if node.module else []))
    elif node.module == PKG or (node.module or "").startswith(PKG + "."):
        source = node.module[len(PKG) + 1:]
    else:
        return []
    return [(a.asname or a.name, below(source, a.name), None) if below(source, a.name) in modules
            else (a.asname or a.name, source, a.name) for a in node.names]


def graph(modules: dict[str, ast.Module]) -> dict[str, set[str]]:
    """{module: the modules it imports}, at its top or in a function."""
    return {m: {source for node in ast.walk(tree) for _, source, _ in imported(node, m, modules) if source != m}
            for m, tree in modules.items()}


def cycles(edges: dict[str, set[str]]) -> list[set[str]]:
    """The groups of modules that import one another, through others or not (Tarjan's strongly connected components of
    more than one module)."""
    index, low, stack, found = {}, {}, [], []

    def visit(v):
        index[v] = low[v] = len(index)
        stack.append(v)
        for w in sorted(edges.get(v, ())):
            if w not in index:
                visit(w)
                low[v] = min(low[v], low[w])
            elif w in stack:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            group = set()
            while not group or w != v:
                w = stack.pop()
                group.add(w)
            if len(group) > 1:
                found.append(group)
    for v in sorted(edges):
        if v not in index:
            visit(v)
    return found


def test_the_modules_import_one_another_in_no_cycle_but_those_allowed():
    edges = graph(sources())
    allowed = {a: {b for x, b in CYCLES_ALLOWED if x == a} for a in edges}
    assert cycles({a: targets - allowed[a] for a, targets in edges.items()}) == []
    groups = cycles(edges)
    assert [(a, b) for a, b in sorted(CYCLES_ALLOWED)
            if b not in edges.get(a, ()) or not any({a, b} <= group for group in groups)] == [], (
        "an import allowed to close a cycle closes none now: take it out of CYCLES_ALLOWED")


def defined(tree: ast.Module) -> set[str]:
    """The names a module binds itself, at its top level: by def, class or assignment, never by import."""
    found, todo = set(), list(tree.body)
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            found.add(node.id)
        elif not isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            todo.extend(ast.iter_child_nodes(node))
    return found


class Module(str):
    """A module of the package, by its name below local_transcribe, as a patch's target."""


class Other:
    """A patch's target that is no module of the package: another object, which does not move with the code."""


class Unread(Exception):
    """A patch whose target this reading cannot tell."""


COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)


def variables(function: ast.AST) -> set[str]:
    """The parameters and variables of a function, with those of the functions in it."""
    return {n.arg if isinstance(n, ast.arg) else n.id for n in ast.walk(function)
            if isinstance(n, ast.arg) or isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


class Patches:
    """The (module, name) pairs the setattr and delattr calls of a test file patch, by line. Their targets are read
    from the code: a module of the package bound by an import, an attribute of one that is a module it imports, a dotted
    string, and the values a name takes from a for loop over a literal tuple or list, or from pytest.mark.parametrize.
    What cannot be read so goes to `unread`."""

    def __init__(self, tree: ast.Module, modules: dict[str, ast.Module]):
        self.modules = modules
        # The names of the test file bound to a module of the package
        self.aliases = {bound: source for node in ast.walk(tree) for bound, source, name in imported(node, "", modules)
                        if name is None}
        self.found: list[tuple[int, str, str]] = []
        self.unread: list[tuple[int, str]] = []
        self.walk(tree, [], [])

    def walk(self, node: ast.AST, scopes: list, loops: list) -> None:
        """`scopes`: the functions `node` is in; `loops`: the for loops and comprehensions it is in, in its function."""
        if isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", None)) in (
                "setattr", "delattr"):
            try:
                self.found += [(node.lineno, module, name) for module, name in self.targets(node, scopes, loops)]
            except Unread as e:
                self.unread.append((node.lineno, f"{ast.unparse(node)[:80]} patches: {e}"))
        children = list(ast.iter_child_nodes(node))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            scopes, loops = [*scopes, node], []
        elif isinstance(node, ast.For):
            self.walk(node.iter, scopes, loops)
            loops, children = [*loops, node], node.body + node.orelse
        elif isinstance(node, COMPREHENSIONS):
            for generator in node.generators:
                self.walk(generator.iter, scopes, loops)
                loops = [*loops, generator]
                for condition in generator.ifs:
                    self.walk(condition, scopes, loops)
            children = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
        for child in children:
            self.walk(child, scopes, loops)

    def targets(self, call: ast.Call, scopes: list, loops: list) -> list[tuple[str, str]]:
        """What `call` patches: monkeypatch's setattr(target, name, value), setattr("pkg.module.name", value),
        delattr(target, name) and delattr("pkg.module.name"), or the builtins."""
        if not call.args:
            raise Unread("no target")
        first, pairs, on_modules = call.args[0], set(), False
        for bound in self.bindings(call.args[:1], scopes, loops):
            target = self.value(first, scopes, bound)
            if isinstance(target, Module):
                on_modules = True
            elif isinstance(target, str):
                pairs.update(self.dotted(target))
        if on_modules:
            if len(call.args) < 2:
                raise Unread("no name")
            for bound in self.bindings(call.args[:2], scopes, loops):
                target, name = self.value(first, scopes, bound), self.value(call.args[1], scopes, bound)
                if isinstance(target, Module):
                    if type(name) is not str:
                        raise Unread("a name not written out")
                    pairs.add((target, name))
        return sorted(pairs)

    def dotted(self, path: str) -> list[tuple[str, str]]:
        if not path.startswith(PKG + "."):
            return []
        parts = path[len(PKG) + 1:].split(".")
        for i in range(len(parts) - 1, 0, -1):
            if ".".join(parts[:i]) in self.modules:
                # An attribute of an object of the module (pkg.module.Class.name) is that object's
                return [(".".join(parts[:i]), parts[i])] if i == len(parts) - 1 else []
        raise Unread(f"{path} is in no module of the package")

    @staticmethod
    def bindings(args: list[ast.AST], scopes: list, loops: list) -> list[dict[str, ast.AST]]:
        """Each set of values that the names `args` read take from the enclosing loops and parametrize decorators,
        those alone being read."""
        needed = {n.id for a in args for n in ast.walk(a) if isinstance(n, ast.Name)}
        used = []
        for loop in reversed(loops):
            if needed & {n.id for n in ast.walk(loop.target) if isinstance(n, ast.Name)}:
                used.insert(0, loop)
                needed |= {n.id for n in ast.walk(loop.iter) if isinstance(n, ast.Name)}
        choices = [{}]
        for scope in scopes:
            for decorator in getattr(scope, "decorator_list", []):
                if not (isinstance(decorator, ast.Call) and ast.unparse(decorator.func) == "pytest.mark.parametrize"):
                    continue
                names = ast.literal_eval(decorator.args[0])
                names = [n.strip() for n in names.split(",")] if isinstance(names, str) else list(names)
                if not needed & set(names):
                    continue
                if not isinstance(decorator.args[1], (ast.List, ast.Tuple)):
                    raise Unread("parametrized by values not written out")
                rows = [row.elts if len(names) > 1 else [row] for row in decorator.args[1].elts]
                choices = [{**c, **dict(zip(names, row))} for c, row in itertools.product(choices, rows)]
        for loop in used:
            grown = []
            for c in choices:
                over = c.get(loop.iter.id, loop.iter) if isinstance(loop.iter, ast.Name) else loop.iter
                if not isinstance(over, (ast.Tuple, ast.List)):
                    raise Unread("a loop over values not written out")
                grown += [{**c, **Patches.unpacked(loop.target, item)} for item in over.elts]
            choices = grown
        return choices

    @staticmethod
    def unpacked(target: ast.AST, value: ast.AST) -> dict[str, ast.AST]:
        if isinstance(target, ast.Name):
            return {target.id: value}
        if isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple) and len(target.elts) == len(value.elts):
            return {k: v for t, x in zip(target.elts, value.elts) for k, v in Patches.unpacked(t, x).items()}
        raise Unread("a loop whose values do not unpack as written")

    def value(self, node: ast.AST, scopes: list, bound: dict[str, ast.AST]):
        """A Module, a constant, or Other."""
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in bound:
                return self.value(bound[node.id], [], {})
            # A parameter or a variable of that name is not the module
            local = any(node.id in variables(s) for s in scopes)
            return Module(self.aliases[node.id]) if node.id in self.aliases and not local else Other
        if isinstance(node, ast.Attribute):
            base = self.value(node.value, scopes, bound)
            if isinstance(base, Module):
                if below(base, node.attr) in self.modules:
                    return Module(below(base, node.attr))
                for n in ast.walk(self.modules[base]):
                    for name, source, taken in imported(n, base, self.modules):
                        if name == node.attr and taken is None:
                            return Module(source)
        return Other


def in_strings(tree: ast.Module, modules) -> list[tuple[int, str, str]]:
    """The module attributes assigned by code a test keeps in a string, to run it in another process."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and PKG in node.value:
            try:
                code = ast.parse(node.value)
            except SyntaxError:
                continue
            aliases = {bound: source for n in ast.walk(code) for bound, source, name in imported(n, "", modules)
                       if name is None}
            found += [(node.lineno + target.lineno - 1, aliases[target.value.id], target.attr)
                      for statement in code.body if isinstance(statement, ast.Assign) for target in statement.targets
                      if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                      and target.value.id in aliases]
    return found


def facade(tree: ast.Module) -> set[str]:
    """The names a package's __init__ lists in its __all__: those front ends call there."""
    return {name for node in tree.body if isinstance(node, ast.Assign)
            and [ast.unparse(t) for t in node.targets] == ["__all__"] for name in ast.literal_eval(node.value)}


def readers(modules: dict[str, ast.Module], source: str, name: str) -> list[str]:
    """The modules that read `name` from the module `source`: imported by name, or as an attribute of the module."""
    found = []
    for m, tree in modules.items():
        binds = [b for node in ast.walk(tree) for b in imported(node, m, modules)]
        aliases = {bound for bound, s, taken in binds if s == source and taken is None}
        if (source, name) in {(s, taken) for _, s, taken in binds} or any(
                isinstance(node, ast.Attribute) and node.attr == name and isinstance(node.value, ast.Name)
                and node.value.id in aliases for node in ast.walk(tree)):
            found.append(m)
    return found


def test_a_name_patched_on_a_module_is_defined_there_and_imported_by_name_nowhere():
    modules = sources()
    by_name = {}  # (module, name): the modules that import that name from it
    for m, tree in modules.items():
        for node in ast.walk(tree):
            for _, source, name in imported(node, m, modules):
                if name is not None:
                    by_name.setdefault((source, name), []).append(m)
    problems, patched = [], 0
    for path in sorted(TESTS.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        patches = Patches(tree, modules)
        problems += [f"{path.name}:{line}: cannot tell what {what}" for line, what in patches.unread]
        for line, module, name in patches.found + in_strings(tree, modules):
            patched += 1
            where = f"{path.name}:{line}: {module}.{name}"
            if name in facade(modules[module]) and name not in defined(modules[module]):
                # Patched on the facade, it reaches front ends only: a module of the package that calls it where it is
                # defined calls the real one
                (source,) = {s for node in modules[module].body for bound, s, _ in imported(node, module, modules)
                             if bound == name}
                problems += [f"{where}: {m} reads {name} from {source}, out of the patch's reach"
                             for m in readers(modules, source, name) if m != module]
            elif name not in defined(modules[module]) and name not in PATCHED_IMPORTS:
                problems.append(f"{where}: {name} is not defined in {module}")
            for importer in by_name.get((module, name), []):
                problems.append(f"{where}: {importer} imports {name} from {module}, out of the patch's reach")
    assert not problems, "\n".join(problems)
    assert patched > 100  # the reading found the patches
