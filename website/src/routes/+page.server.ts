import iris from '#lib/snippets/iris.rs?raw';
import { highlight } from '#lib/server/highlight.ts';
import { examples } from '#lib/server/examples.ts';

export const load = async () => ({
	iris: await highlight(iris),
	exampleCount: examples.length
});
