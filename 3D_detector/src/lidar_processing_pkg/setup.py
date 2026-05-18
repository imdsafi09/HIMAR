from setuptools import setup
from glob import glob
import os

package_name = 'lidar_processing_pkg'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        (os.path.join('share', package_name), ['package.xml']),
        (os.path.join('share', package_name), glob('launch/*.launch.py')),  # Assuming you have launch files
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='your_name',
    maintainer_email='your_email@example.com',
    description='LiDAR processing with YOLOv5 in ROS 2',
    license='Apache License 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'lidar_processing_node = lidar_processing_pkg.lidar_processing_node:main',  # Include your lidar node
            'merge = lidar_processing_pkg.merge:main',  # Include merge.py as executable
        ],
    },
)

