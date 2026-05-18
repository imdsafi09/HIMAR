import rclpy
from rclpy.node import Node
from visualization_msgs.msg import MarkerArray

class BoundingBoxMerger(Node):
    def __init__(self):
        super().__init__('bounding_box_merger')

        # Dictionary to store bounding boxes permanently
        self.permanent_bounding_boxes = {}

        # Subscriber to the 3D bounding boxes topic
        self.subscription = self.create_subscription(
            MarkerArray,
            '/ouster/bounding_boxes_3d',  # Topic with 3D bounding boxes
            self.bounding_box_callback,
            10
        )

        # Publisher for the merged bounding boxes
        self.merged_bbox_publisher = self.create_publisher(MarkerArray, '/merged_bounding_boxes', 10)

        self.get_logger().info("Bounding Box Merger Node initialized.")

    def bounding_box_callback(self, msg: MarkerArray):
        # Loop through the incoming bounding boxes and merge them permanently
        for marker in msg.markers:
            bbox_id = marker.id

            # Ignore invalid bounding boxes (e.g., those stuck at origin)
            if marker.pose.position.x == 0.0 and marker.pose.position.y == 0.0:
                self.get_logger().warn(f"Skipping bounding box at origin (0, 0) - ID: {bbox_id}")
                continue

            # If the bounding box is new, add it permanently
            if bbox_id not in self.permanent_bounding_boxes:
                self.permanent_bounding_boxes[bbox_id] = marker
                self.get_logger().info(f"New bounding box detected and added: ID {bbox_id}")
            else:
                # Update position if bounding box already exists
                self.permanent_bounding_boxes[bbox_id].pose = marker.pose
                self.get_logger().info(f"Updated bounding box position: ID {bbox_id}")

        # Always publish all bounding boxes that have been detected so far
        self.publish_merged_bounding_boxes()

    def publish_merged_bounding_boxes(self):
        merged_marker_array = MarkerArray()

        # Permanently publish all bounding boxes that were ever detected
        for _, marker in self.permanent_bounding_boxes.items():
            merged_marker_array.markers.append(marker)

        # Publish the merged bounding boxes
        self.merged_bbox_publisher.publish(merged_marker_array)

        self.get_logger().info(f"Published {len(self.permanent_bounding_boxes)} permanently merged bounding boxes.")

    def on_shutdown(self):
        self.get_logger().info("Shutting down Bounding Box Merger Node.")

def main(args=None):
    rclpy.init(args=args)
    bounding_box_merger = BoundingBoxMerger()

    # Register the shutdown hook
    rclpy.get_default_context().on_shutdown(bounding_box_merger.on_shutdown)

    rclpy.spin(bounding_box_merger)
    bounding_box_merger.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

