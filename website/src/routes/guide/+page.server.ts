import firstModel from '#lib/snippets/first_model.rs?raw';
import missing from '#lib/snippets/missing.rs?raw';
import pipeline from '#lib/snippets/pipeline.rs?raw';
import python from '#lib/snippets/python.py?raw';
import pythonTune from '#lib/snippets/python_tune.py?raw';
import validation from '#lib/snippets/validation.rs?raw';
import { highlight } from '#lib/server/highlight.ts';

export const load = async () => ({
	install: await highlight('cargo add machlearn\ncargo add ndarray@0.17', 'shellscript'),
	firstModel: await highlight(firstModel),
	pipeline: await highlight(pipeline),
	missing: await highlight(missing),
	features: await highlight('cargo add machlearn --features csv,parallel', 'shellscript'),
	pythonInstall: await highlight('pip install machlearn-rs', 'shellscript'),
	python: await highlight(python, 'python'),
	pythonTune: await highlight(pythonTune, 'python'),
	validation: await highlight(validation)
});
