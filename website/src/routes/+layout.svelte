<script lang="ts">
	import '../app.css';
	import { page } from '$app/state';
	import { resolve } from '$app/paths';
	import favicon from '#lib/assets/favicon.svg';
	import logoMark from '#lib/assets/logo-mark.svg';
	import { CRATES_IO, DOCS_RS, PYPI, REPO } from '#lib/site.ts';
	import type { LayoutProps } from './$types';

	let { children }: LayoutProps = $props();

	const section = $derived(page.route.id?.split('/')[1]);
</script>

<svelte:head>
	<link rel="icon" href={favicon} />
</svelte:head>

<a class="skip" href="#content">Skip to content</a>

<header class="wrap">
	<a class="brand" href={resolve('/')}>
		<img src={logoMark} alt="" width="32" height="32" />
		MachLearn
	</a>
	<nav aria-label="Main">
		<a href={resolve('/guide')} aria-current={section === 'guide' ? 'page' : undefined}>Guide</a>
		<a href={resolve('/examples')} aria-current={section === 'examples' ? 'page' : undefined}>
			Examples
		</a>
		<a href={DOCS_RS}>Rust API</a>
		<a href={resolve('/python')} aria-current={section === 'python' ? 'page' : undefined}>
			Python API
		</a>
		<a href={REPO}>GitHub</a>
	</nav>
</header>

<main id="content" tabindex="-1">
	{@render children()}
</main>

<footer>
	<div class="wrap">
		<p>MachLearn is pre-1.0. APIs may change between versions, and it isn’t recommended for production yet.</p>
		<nav aria-label="Project">
			<a href={CRATES_IO}>crates.io</a>
			<a href={PYPI}>PyPI</a>
			<a href="{REPO}/blob/main/TODO.md">Roadmap</a>
			<a href="{REPO}/blob/main/LICENSE-MIT">MIT</a>
			<a href="{REPO}/blob/main/LICENSE-APACHE">Apache 2.0</a>
		</nav>
	</div>
</footer>

<style>
	.skip {
		position: absolute;
		left: -999px;
		padding: 0.5rem 1rem;
		background: var(--ink);
		color: var(--surface);
	}

	.skip:focus {
		left: 1rem;
		top: 1rem;
		z-index: 2;
	}

	header {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: space-between;
		gap: 0.25rem 2rem;
		padding-block: 1.25rem;
	}

	.brand {
		display: flex;
		align-items: center;
		gap: 0.55rem;
		font-size: 1.25rem;
		font-weight: 700;
		letter-spacing: -0.03em;
		text-decoration: none;
	}

	nav {
		display: flex;
		flex-wrap: wrap;
		gap: 0 1.4rem;
	}

	nav a {
		padding-block: 0.35rem;
		text-decoration: none;
	}

	nav a:hover,
	nav a[aria-current] {
		text-decoration: underline;
		text-decoration-thickness: 2px;
	}

	main {
		min-height: 60vh;
		outline: none;
	}

	footer {
		margin-top: clamp(4rem, 8vw, 7rem);
		border-top: 1px solid var(--line);
		color: var(--ink-2);
		font-size: 0.95rem;
	}

	footer .wrap {
		display: flex;
		flex-wrap: wrap;
		justify-content: space-between;
		gap: 1rem 3rem;
		padding-block: 2rem 3rem;
	}
</style>
