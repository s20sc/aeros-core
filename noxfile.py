"""Nox test automation."""

import nox

PYTHON_VERSIONS = ["3.11", "3.12"]


@nox.session(python=PYTHON_VERSIONS)
def tests(session):
    session.install(".[dev]")
    session.run("pytest", "tests/", "-v", "--cov=src/aeros", "--cov-report=term-missing")


@nox.session
def lint(session):
    session.install("ruff")
    session.run("ruff", "check", "src/")


@nox.session
def typecheck(session):
    session.install("mypy")
    session.run("mypy", "src/")


@nox.session
def cov(session):
    session.install(".[dev]")
    session.run("pytest", "tests/", "--cov=src/aeros", "--cov-report=html")
    session.run("coverage", "html")
