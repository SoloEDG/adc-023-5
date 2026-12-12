.PHONY: check demo bench takeover-demo takeover-bench
check:
	python3 -m unittest discover -s tests -v
	python3 -m compileall -q arl

demo:
	python3 -m arl.cli

takeover-demo:
	python3 -m arl.takeover_cli

bench:
	python3 -m benchmarks.run

takeover-bench:
	python3 -m benchmarks.takeover
