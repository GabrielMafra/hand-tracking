from hand_tracking.adapters.photos import PhotosAdapter

AdapterRegistry: dict[str, type] = {
    "photos": PhotosAdapter,
}
