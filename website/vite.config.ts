import adapter from '@sveltejs/adapter-static';
import { sveltekit } from '@sveltejs/kit/vite';
import { defineConfig } from 'vite';

export default defineConfig({
	plugins: [
		sveltekit({
			compilerOptions: {
				runes: ({ filename }) =>
					filename.split(/[/\\]/).includes('node_modules') ? undefined : true
			},
			// GitHub Pages serves 404.html for any path it cannot find.
			adapter: adapter({ fallback: '404.html' }),
			// The site lives at https://mach-learn.github.io/machlearn/.
			paths: { base: '/machlearn' }
		})
	]
});
