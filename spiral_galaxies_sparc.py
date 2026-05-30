"""
Spiral Galaxy Identification from SPARC Database
================================================

This module provides functionality to identify and classify spiral galaxies
from the SPARC (Spitzer Photometry and Accurate Rotation Curves) database.

The SPARC database contains accurate rotation curves and photometric data
for nearby galaxies, with morphological classifications from 0-11, where:
  - Type 0: S0 (lenticular)
  - Type 1-9: Spiral galaxies (Sa to Sm)
  - Type 10: Dwarf irregular
  - Type 11: Dwarf spheroidal

Author: dominAstro
Date: 2026-05-30
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass


@dataclass
class SpiralGalaxy:
    """Data class to represent a spiral galaxy from SPARC database."""
    name: str
    ra: float  # Right Ascension (degrees)
    dec: float  # Declination (degrees)
    nvel: int  # Number of velocity measurements
    type: int  # Morphological type (1-9 for spirals)
    distance: float  # Distance in Mpc
    distance_flag: int  # Distance reliability flag
    inclination: float  # Inclination angle in degrees
    l36: float  # 3.6 micron luminosity (Giga Lsun)
    reff: float  # Effective radius (kpc)
    sbeff: float  # Effective surface brightness (Lsun/pc^2)
    rdisk: float  # Disk scale radius (kpc)
    sbdisk: float  # Disk surface brightness (Lsun/pc^2)
    mhi: float  # HI mass (Giga Msun)
    rhi: float  # HI radius (kpc)
    vflat: float  # Flat rotation velocity (km/s)
    qual: int  # Quality flag


class SpiralGalaxyIdentifier:
    """
    Identifies and analyzes spiral galaxies from SPARC database.
    
    Spiral galaxies are identified by Type values between 1 and 9,
    which correspond to Sa through Sm morphological classifications.
    """
    
    # SPARC morphological type classifications
    SPIRAL_TYPES = {
        1: 'Sa',      # Early spiral
        2: 'Sab',
        3: 'Sb',      # Intermediate spiral
        4: 'Sbc',
        5: 'Sc',      # Late spiral
        6: 'Scd',
        7: 'Sd',
        8: 'Sm',      # Magellanic/irregular spiral
        9: 'Sp'       # Peculiar spiral
    }
    
    def __init__(self, sparc_csv_path: str):
        """
        Initialize the identifier with SPARC database.
        
        Parameters:
        -----------
        sparc_csv_path : str
            Path to the SPARC_Data.csv file
        """
        self.df_original = pd.read_csv(sparc_csv_path)
        self.spirals: List[SpiralGalaxy] = []
        self.spiral_names: List[str] = []
    
    def load_spiral_galaxies(self) -> List[SpiralGalaxy]:
        """
        Load and filter spiral galaxies from SPARC database.
        
        Spiral galaxies are those with Type values 1-9 (Sa through Sp).
        Excludes lenticulars (Type 0), irregulars (Type 10), and spheroidals (Type 11).
        
        Returns:
        --------
        List[SpiralGalaxy]
            List of identified spiral galaxies with complete data
        """
        # Skip the first two rows (units and formatting)
        df_galaxies = self.df_original.iloc[2:].copy()
        
        # Convert Type to numeric, handling errors
        df_galaxies['Type'] = pd.to_numeric(df_galaxies['Type'], errors='coerce')
        
        # Filter for spiral galaxies (Type 1-9)
        spiral_mask = (df_galaxies['Type'] >= 1) & (df_galaxies['Type'] <= 9)
        spiral_df = df_galaxies[spiral_mask].copy()
        
        # Convert numeric columns
        numeric_cols = ['Nvel', 'Type', 'Dist', 'f_Dist', 'i', 'L3.6', 'Reff', 
                       'SBeff', 'Rdisk', 'SBdisk', 'MHI', 'RHI', 'Vflat', 'Qual']
        
        for col in numeric_cols:
            if col in spiral_df.columns:
                spiral_df[col] = pd.to_numeric(spiral_df[col], errors='coerce')
        
        # Create SpiralGalaxy objects
        self.spirals = []
        for idx, row in spiral_df.iterrows():
            try:
                galaxy = SpiralGalaxy(
                    name=str(row['Name']).strip(),
                    ra=float(row['_RAJ2000']),
                    dec=float(row['_DEJ2000']),
                    nvel=int(row['Nvel']) if pd.notna(row['Nvel']) else 0,
                    type=int(row['Type']) if pd.notna(row['Type']) else 0,
                    distance=float(row['Dist']) if pd.notna(row['Dist']) else 0.0,
                    distance_flag=int(row['f_Dist']) if pd.notna(row['f_Dist']) else 0,
                    inclination=float(row['i']) if pd.notna(row['i']) else 0.0,
                    l36=float(row['L3.6']) if pd.notna(row['L3.6']) else 0.0,
                    reff=float(row['Reff']) if pd.notna(row['Reff']) else 0.0,
                    sbeff=float(row['SBeff']) if pd.notna(row['SBeff']) else 0.0,
                    rdisk=float(row['Rdisk']) if pd.notna(row['Rdisk']) else 0.0,
                    sbdisk=float(row['SBdisk']) if pd.notna(row['SBdisk']) else 0.0,
                    mhi=float(row['MHI']) if pd.notna(row['MHI']) else 0.0,
                    rhi=float(row['RHI']) if pd.notna(row['RHI']) else 0.0,
                    vflat=float(row['Vflat']) if pd.notna(row['Vflat']) else 0.0,
                    qual=int(row['Qual']) if pd.notna(row['Qual']) else 0
                )
                self.spirals.append(galaxy)
            except (ValueError, KeyError) as e:
                print(f"Warning: Could not parse galaxy at row {idx}: {e}")
        
        # Extract galaxy names
        self.spiral_names = [g.name for g in self.spirals]
        
        return self.spirals
    
    def get_spiral_names(self) -> List[str]:
        """
        Get list of spiral galaxy names.
        
        Returns:
        --------
        List[str]
            Array of spiral galaxy names
        """
        return self.spiral_names
    
    def print_spiral_galaxies(self, detailed: bool = False) -> None:
        """
        Print spiral galaxies row-by-row.
        
        Parameters:
        -----------
        detailed : bool
            If True, print detailed information; if False, print summary
        """
        if not self.spirals:
            print("No spiral galaxies loaded. Call load_spiral_galaxies() first.")
            return
        
        print("\n" + "="*100)
        print("SPIRAL GALAXIES FROM SPARC DATABASE")
        print("="*100)
        
        for idx, galaxy in enumerate(self.spirals, 1):
            if detailed:
                print(f"\n[{idx}] {galaxy.name}")
                print(f"    Type: {galaxy.type} ({self.SPIRAL_TYPES.get(galaxy.type, 'Unknown')})")
                print(f"    RA/Dec: {galaxy.ra:.4f}° / {galaxy.dec:.4f}°")
                print(f"    Distance: {galaxy.distance:.2f} Mpc (flag: {galaxy.distance_flag})")
                print(f"    Inclination: {galaxy.inclination:.1f}°")
                print(f"    Flat Rotation Velocity: {galaxy.vflat:.1f} km/s")
                print(f"    3.6μm Luminosity: {galaxy.l36:.3f} Giga Lsun")
                print(f"    HI Mass: {galaxy.mhi:.3f} Giga Msun")
                print(f"    Quality: {galaxy.qual}")
            else:
                type_str = self.SPIRAL_TYPES.get(galaxy.type, 'Unknown')
                print(f"[{idx:3d}] {galaxy.name:<12} | Type: {galaxy.type} ({type_str:4s}) | "
                      f"Dist: {galaxy.distance:6.2f} Mpc | Vflat: {galaxy.vflat:7.1f} km/s | "
                      f"i: {galaxy.inclination:5.1f}°")
        
        print("\n" + "="*100)
        print(f"Total Spiral Galaxies: {len(self.spirals)}")
        print("="*100 + "\n")
    
    def filter_by_distance(self, min_distance: float = 0.0, 
                          max_distance: float = np.inf) -> List[SpiralGalaxy]:
        """
        Filter spiral galaxies by distance range.
        
        Parameters:
        -----------
        min_distance : float
            Minimum distance in Mpc
        max_distance : float
            Maximum distance in Mpc
        
        Returns:
        --------
        List[SpiralGalaxy]
            Filtered list of galaxies
        """
        return [g for g in self.spirals 
                if min_distance <= g.distance <= max_distance]
    
    def filter_by_velocity(self, min_vel: float = 0.0, 
                          max_vel: float = np.inf) -> List[SpiralGalaxy]:
        """
        Filter spiral galaxies by flat rotation velocity.
        
        Parameters:
        -----------
        min_vel : float
            Minimum velocity in km/s
        max_vel : float
            Maximum velocity in km/s
        
        Returns:
        --------
        List[SpiralGalaxy]
            Filtered list of galaxies
        """
        return [g for g in self.spirals 
                if min_vel <= g.vflat <= max_vel]
    
    def filter_by_type(self, galaxy_types: List[int]) -> List[SpiralGalaxy]:
        """
        Filter spiral galaxies by morphological type.
        
        Parameters:
        -----------
        galaxy_types : List[int]
            List of morphological types (1-9)
        
        Returns:
        --------
        List[SpiralGalaxy]
            Filtered list of galaxies
        """
        return [g for g in self.spirals if g.type in galaxy_types]
    
    def get_statistics(self, galaxies: Optional[List[SpiralGalaxy]] = None) -> Dict:
        """
        Calculate statistics for spiral galaxies.
        
        Parameters:
        -----------
        galaxies : Optional[List[SpiralGalaxy]]
            List of galaxies to analyze. If None, uses all loaded spirals.
        
        Returns:
        --------
        Dict
            Dictionary containing statistical summaries
        """
        if galaxies is None:
            galaxies = self.spirals
        
        if not galaxies:
            return {}
        
        distances = [g.distance for g in galaxies if g.distance > 0]
        velocities = [g.vflat for g in galaxies if g.vflat > 0]
        inclinations = [g.inclination for g in galaxies if g.inclination > 0]
        luminosities = [g.l36 for g in galaxies if g.l36 > 0]
        
        stats = {
            'total_count': len(galaxies),
            'distance': {
                'mean': np.mean(distances) if distances else 0,
                'std': np.std(distances) if distances else 0,
                'min': np.min(distances) if distances else 0,
                'max': np.max(distances) if distances else 0
            },
            'velocity': {
                'mean': np.mean(velocities) if velocities else 0,
                'std': np.std(velocities) if velocities else 0,
                'min': np.min(velocities) if velocities else 0,
                'max': np.max(velocities) if velocities else 0
            },
            'inclination': {
                'mean': np.mean(inclinations) if inclinations else 0,
                'std': np.std(inclinations) if inclinations else 0
            },
            'luminosity': {
                'mean': np.mean(luminosities) if luminosities else 0,
                'std': np.std(luminosities) if luminosities else 0,
                'min': np.min(luminosities) if luminosities else 0,
                'max': np.max(luminosities) if luminosities else 0
            }
        }
        
        return stats
    
    def print_statistics(self, galaxies: Optional[List[SpiralGalaxy]] = None) -> None:
        """Print formatted statistics for spiral galaxies."""
        stats = self.get_statistics(galaxies)
        
        if not stats:
            print("No galaxies to analyze.")
            return
        
        print("\n" + "="*70)
        print("SPIRAL GALAXY STATISTICS")
        print("="*70)
        print(f"Total Galaxies: {stats['total_count']}")
        
        print("\nDistance Statistics (Mpc):")
        print(f"  Mean: {stats['distance']['mean']:.2f} ± {stats['distance']['std']:.2f}")
        print(f"  Range: {stats['distance']['min']:.2f} - {stats['distance']['max']:.2f}")
        
        print("\nFlat Rotation Velocity (km/s):")
        print(f"  Mean: {stats['velocity']['mean']:.1f} ± {stats['velocity']['std']:.1f}")
        print(f"  Range: {stats['velocity']['min']:.1f} - {stats['velocity']['max']:.1f}")
        
        print("\nInclination Angle (degrees):")
        print(f"  Mean: {stats['inclination']['mean']:.1f} ± {stats['inclination']['std']:.1f}")
        
        print("\n3.6μm Luminosity (Giga Lsun):")
        print(f"  Mean: {stats['luminosity']['mean']:.2f} ± {stats['luminosity']['std']:.2f}")
        print(f"  Range: {stats['luminosity']['min']:.2f} - {stats['luminosity']['max']:.2f}")
        print("="*70 + "\n")
    
    def export_to_csv(self, output_path: str = 'spiral_galaxies_filtered.csv') -> None:
        """
        Export spiral galaxies to CSV file.
        
        Parameters:
        -----------
        output_path : str
            Path to output CSV file
        """
        if not self.spirals:
            print("No spiral galaxies to export.")
            return
        
        data = {
            'Name': [g.name for g in self.spirals],
            'Type': [g.type for g in self.spirals],
            'RA': [g.ra for g in self.spirals],
            'Dec': [g.dec for g in self.spirals],
            'Distance_Mpc': [g.distance for g in self.spirals],
            'Inclination_deg': [g.inclination for g in self.spirals],
            'Vflat_kms': [g.vflat for g in self.spirals],
            'L36_Glsun': [g.l36 for g in self.spirals],
            'MHI_Gmsun': [g.mhi for g in self.spirals],
            'RHI_kpc': [g.rhi for g in self.spirals]
        }
        
        df_export = pd.DataFrame(data)
        df_export.to_csv(output_path, index=False)
        print(f"Exported {len(self.spirals)} spiral galaxies to {output_path}")


# Example usage
if __name__ == "__main__":
    # Initialize the identifier with SPARC database
    identifier = SpiralGalaxyIdentifier('SPARC_Data.csv')
    
    # Load spiral galaxies
    spirals = identifier.load_spiral_galaxies()
    print(f"\nLoaded {len(spirals)} spiral galaxies from SPARC database")
    
    # Get array of galaxy names
    spiral_names = identifier.get_spiral_names()
    print(f"Galaxy names array: {spiral_names[:10]}...")  # Show first 10
    
    # Print all spirals (summary)
    identifier.print_spiral_galaxies(detailed=False)
    
    # Print statistics
    identifier.print_statistics()
    
    # Filter examples
    print("\n--- FILTER EXAMPLES ---")
    nearby = identifier.filter_by_distance(max_distance=10)
    print(f"Nearby spirals (< 10 Mpc): {len(nearby)}")
    
    fast_rotators = identifier.filter_by_velocity(min_vel=150)
    print(f"Fast rotators (> 150 km/s): {len(fast_rotators)}")
    
    late_types = identifier.filter_by_type([5, 6, 7, 8])  # Sc, Scd, Sd, Sm
    print(f"Late-type spirals (Sc-Sm): {len(late_types)}")
    
    # Export filtered results
    identifier.export_to_csv('spiral_galaxies_filtered.csv')
