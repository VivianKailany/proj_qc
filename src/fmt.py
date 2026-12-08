"""Formatacao de numeros para LaTeX/tabelas (separador de milhar \\, e virgula decimal)."""


def th(x):
    return f"{int(round(x)):,}".replace(",", "\\,")


def fmt_t(sec):
    if sec >= 1:
        return f"{sec:.2f}".replace(".", ",") + "\\,s"
    if sec >= 1e-3:
        v = sec * 1e3
        return (f"{v:.3g}" if v < 100 else f"{v:.0f}").replace(".", ",") + "\\,ms"
    return f"{sec * 1e6:.0f}\\,$\\mu$s"


def fmt_iqr(med, q1, q3):
    """'7,7 ms [7,6--7,9]' com a unidade da mediana."""
    if med >= 1:
        k, u = 1.0, "s"
    elif med >= 1e-3:
        k, u = 1e3, "ms"
    else:
        k, u = 1e6, "$\\mu$s"
    f = lambda v: (f"{v * k:.3g}" if v * k < 100 else f"{v * k:.0f}").replace(".", ",")  # noqa: E731
    return f"{f(med)}\\,{u} [{f(q1)}--{f(q3)}]"


def sci(x):
    if x == 0:
        return "0"
    m, e = f"{x:.1e}".split("e")
    return f"{m.replace('.', ',')}$\\times10^{{{int(e)}}}$"


def esc(t):
    return str(t).replace("_", "\\_").replace("&", "\\&").replace("%", "\\%").replace("#", "\\#")
