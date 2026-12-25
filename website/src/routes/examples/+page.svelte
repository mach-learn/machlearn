<script lang="ts">
	import { resolve } from '$app/paths';
	import type { PageProps } from './$types';

	let { data }: PageProps = $props();
	let query = $state('');

	const groups = $derived.by(() => {
		const words = query.toLowerCase().split(/[\s_]+/).filter(Boolean);
		return data.groups
			.map((group) => ({
				...group,
				examples: group.examples.filter((example) => {
					const text = `${example.name} ${example.summary} ${group.title}`.toLowerCase();
					return words.every((word) => text.includes(word));
				})
			}))
			.filter((group) => group.examples.length > 0);
	});
	const count = $derived(groups.reduce((total, group) => total + group.examples.length, 0));
</script>

<svelte:head>
	<title>Examples · MachLearn</title>
	<meta name="description" content="Runnable MachLearn programs for every estimator, transformer and metric." />
</svelte:head>

<div class="wrap page">
	<h1>Examples</h1>
	<p>Each one is a complete program from the repository. Clone it, then run any example from the root.</p>

	<div class="filter">
		<label for="filter">Filter examples</label>
		<input id="filter" type="search" bind:value={query} autocomplete="off" />
		<span class="muted" role="status">{count} {count === 1 ? 'example' : 'examples'}</span>
	</div>

	{#each groups as group (group.title)}
		<section>
			<h2>{group.title}</h2>
			<ul>
				{#each group.examples as example (example.name)}
					<li>
						<a href={resolve('/examples/[name]', { name: example.name })}>{example.name}</a>
						<span>{example.summary}</span>
					</li>
				{/each}
			</ul>
		</section>
	{:else}
		<p>No example matches “{query}”. Try a model name, such as “ridge”.</p>
	{/each}
</div>

<style>
	.page {
		display: grid;
		gap: 1.25rem;
		padding-top: clamp(1.5rem, 4vw, 3.5rem);
	}

	.filter {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.5rem 1rem;
		margin-block: 0.75rem 1rem;
	}

	label {
		font-weight: 600;
	}

	input {
		width: min(100%, 20rem);
		height: 2.75rem;
		padding: 0 0.75rem;
		border: 1px solid var(--ink-2);
		border-radius: 4px;
		background: var(--surface);
		color: inherit;
		font: inherit;
	}

	section {
		display: grid;
		gap: 0.5rem 2rem;
		padding-block: 1.25rem;
		border-top: 1px solid var(--line);
	}

	h2 {
		font-size: 1.125rem;
		letter-spacing: -0.01em;
		line-height: 1.6;
	}

	ul {
		display: grid;
		gap: 0.6rem;
		margin: 0;
		padding: 0;
		list-style: none;
	}

	li {
		display: grid;
		gap: 0 1.5rem;
		align-items: baseline;
	}

	li a {
		font-family: var(--mono);
		font-size: 0.9rem;
		overflow-wrap: anywhere;
	}

	li span {
		color: var(--ink-2);
	}

	@media (min-width: 60rem) {
		section {
			grid-template-columns: 14rem 1fr;
		}

		li {
			grid-template-columns: 18rem 1fr;
		}
	}
</style>
