<script lang="ts">
	import { page } from '$app/state';
	import { resolve } from '$app/paths';
</script>

<svelte:head><title>Page not found · MachLearn</title></svelte:head>

<div class="wrap">
	<h1>{page.status === 404 ? 'That page doesn’t exist' : 'Something went wrong'}</h1>
	<p>Try the <a href={resolve('/examples')}>examples</a> or go back to the <a href={resolve('/')}>home page</a>.</p>
</div>

<style>
	.wrap {
		display: grid;
		gap: 1rem;
		padding-top: 4rem;
	}
</style>
